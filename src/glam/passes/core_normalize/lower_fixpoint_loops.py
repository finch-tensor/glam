"""Lower each fixpoint loop to a while loop which runs until an iteration
leaves every input of the loop unchanged, as FixpointInputsAnalysisPass
finds them. The tensors a fixpoint loop names only name it. E.g.

    fixpoint(D)
        D_new[j] min= D[i] + G[i, j]
        D[i] min= D_new[i]
    end

becomes

    n = size(D, 0)
    D_prev = Tensor(n[])
    changed[] = true
    while changed[]
        D_prev[i0] = D[i0]
        D_new[j] min= D[i] + G[i, j]
        D[i] min= D_new[i]
        changed[] or= D[i0] != D_prev[i0]
    end

Comparing every input rather than the named tensors only stops at the
fixpoint of the loop, not at an iteration which happens to leave the named
tensors unchanged while another input still changes.

A reduction which is not in place overwrites the scalar it writes, so with
several tensors each is compared into a scalar of its own, and changed is
their or. A break in the loop still leaves the while loop.

The pass runs after the optimizations, so that they see the fixpoint loops.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from finch.algebra import ffuncs
from finch.symbolic import gensym

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    PointwiseCall,
    Einsum,
    Expression,
    FixpointLoop,
    Function,
    IfElse,
    Index,
    Literal,
    Node,
    While,
    FunctionCall,
    TENSOR,
)
from ...ir.formats import fiber_ftype
from ..core_analyze.fixpoint_inputs import FixpointInputsAnalysisPass
from ..passes import GlamPassContext, Pass
from ..utils import define_extent

# The format of the scalars which record whether a tensor changed.
CHANGED_FORMAT = fiber_ftype((), np.False_)


def _overwrite(tns: Alias, idxs: tuple[Index, ...], arg: Expression) -> Einsum:
    return Einsum(Literal(ffuncs.overwrite), tns, idxs, arg)


def _any(flags: list[Alias]) -> Expression:
    """The or of the scalars flags."""
    expression: Expression = Access(flags[0], ())
    for flag in flags[1:]:
        expression = PointwiseCall(Literal(ffuncs.logical_or), (expression, Access(flag, ())))
    return expression


class LowerFixpointLoops(Pass[Function]):
    """Pass that lowers fixpoint loops to while loops which compare the
    inputs of each fixpoint loop to their values before each iteration."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.formats = context.formats
        # TODO: statements which do not lead to the fixpoint of the named
        # tensors, such as a counter of the iterations, keep the inputs they
        # write from settling. A later pass should move them out of the loop.
        self.inputs = context.get_result(FixpointInputsAnalysisPass)
        program = replace(program, body=Body(self._rewrite(program.body.bodies)))
        context.rebuild_cfg(program)
        return program

    def _rewrite(self, bodies: tuple[Node, ...]) -> tuple[Node, ...]:
        statements: list[Node] = []
        for statement in bodies:
            match statement:
                case FixpointLoop(_, loop_bodies):
                    statements.extend(
                        self._lower(
                            self.inputs[id(statement)], self._rewrite(loop_bodies)
                        )
                    )
                case While(_, loop_bodies):
                    statements.append(
                        replace(statement, bodies=self._rewrite(loop_bodies))
                    )
                case IfElse(_, if_bodies, else_bodies):
                    statements.append(
                        replace(
                            statement,
                            if_bodies=self._rewrite(if_bodies),
                            else_bodies=self._rewrite(else_bodies),
                        )
                    )
                case _:
                    statements.append(statement)
        return tuple(statements)

    def _flag(self, name: str) -> Alias:
        alias = Alias(gensym(name))
        self.formats[alias] = CHANGED_FORMAT
        return alias

    def _create_prev(self, tns: Alias) -> tuple[Alias, list[Node]]:
        """A fresh tensor in the format of tns, and the statements creating
        it. A scalar needs no creation."""
        prev = Alias(gensym(f"{tns.name}_prev"))
        fmt = self.formats[tns]
        self.formats[prev] = fmt
        if fmt.ndim == 0:
            return prev, []
        statements: list[Node] = []
        extents: list[Expression] = []
        for k in range(fmt.ndim):
            definition, extent = define_extent(tns, k, self.formats)
            statements.append(definition)
            extents.append(extent)
        statements.append(FunctionCall(prev, Literal(TENSOR), tuple(extents)))
        return prev, statements

    def _lower(self, tnss: tuple[Alias, ...], bodies: tuple[Node, ...]) -> list[Node]:
        changed = self._flag("changed")
        creations: list[Node] = []
        snapshots: list[Node] = []
        comparisons: list[Node] = []
        flags: list[Alias] = []
        for tns in tnss:
            prev, created = self._create_prev(tns)
            creations.extend(created)
            idxs = tuple(Index(f"i{k}") for k in range(self.formats[tns].ndim))
            snapshots.append(_overwrite(prev, idxs, Access(tns, idxs)))
            flag = changed if len(tnss) == 1 else self._flag(f"{tns.name}_changed")
            flags.append(flag)
            # Without indices there is nothing to reduce, so the comparison
            # overwrites the flag.
            op = ffuncs.logical_or if idxs else ffuncs.overwrite
            ne = PointwiseCall(Literal(ffuncs.ne), (Access(tns, idxs), Access(prev, idxs)))
            comparisons.append(Einsum(Literal(op), flag, (), ne))
        if len(tnss) > 1:
            comparisons.append(_overwrite(changed, (), _any(flags)))
        # Without inputs, every iteration is the same as the first.
        if not tnss:
            comparisons.append(_overwrite(changed, (), Literal(False)))
        loop = While(Access(changed, ()), (*snapshots, *bodies, *comparisons))
        return [*creations, _overwrite(changed, (), Literal(True)), loop]
