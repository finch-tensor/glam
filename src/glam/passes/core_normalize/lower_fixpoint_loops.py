"""Lower each fixpoint loop to a while loop which runs until an iteration
leaves every input of the loop unchanged. The tensors a fixpoint loop names
only name it. E.g.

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

The inputs of a fixpoint loop are the tensors an iteration reads before it
writes them, and which the loop writes, e.g. level and frontier, but not
unvisited, which is written before it is read, or G, which the loop does not
write, in

    fixpoint(level)
        level[i] = level[i] | (frontier[i] * level_idx[])
        unvisited[i] = level[i] == 0
        frontier[j] or= frontier[i] and G[i, j] and unvisited[j]
    end

An iteration leaving every input unchanged leaves every later iteration
unchanged too, so the loop has reached its fixpoint. A tensor the loop does
not write is loop invariant, and need not be compared.

A write in a branch hides a read before it only if the other branch writes
too, and a write in a nested loop, which may not run, hides none. A read after
a write in the same branch or loop body is not exposed, e.g. the stored count
of an active set computed and used in one branch.

The aliases GlamPassContext.recomputed holds, such as active sets and their
buffers, are written by every iteration from the inputs before they are
read, so they are no inputs. They look like ones when FormatSwapping writes
and reads them in different branches on the same flag.

The pass runs after the optimizations, so that they see the fixpoint loops.
"""

from __future__ import annotations

from collections.abc import Set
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
from ..core_analyze.liveness_analysis import (
    get_definitions_in_stmt,
    get_variables_in_expr,
    get_variables_in_stmt,
)
from ..passes import GlamPassContext, Pass
from ..utils import define_extent, nested_statements

# The format of the scalars which record whether a tensor changed.
CHANGED_FORMAT = fiber_ftype((), np.False_)


# The inputs of each fixpoint loop, keyed by the id of the loop.
FixpointInputs = dict[int, tuple[Alias, ...]]


def _upward_exposed(
    bodies: tuple[Node, ...], live: frozenset[Alias] = frozenset()
) -> set[Alias]:
    """The aliases bodies may read before writing them, given the aliases
    live after them."""
    exposed = set(live)
    for statement in reversed(bodies):
        match statement:
            case IfElse(cond, if_bodies, else_bodies):
                after = frozenset(exposed)
                exposed = (
                    _upward_exposed(if_bodies, after)
                    | _upward_exposed(else_bodies, after)
                    | get_variables_in_expr(cond)
                )
            case While(_, loop_bodies) | FixpointLoop(_, loop_bodies):
                # The body may run any number of times, so a read in one
                # iteration may precede a write in the iteration before it.
                if isinstance(statement, While):
                    exposed |= get_variables_in_expr(statement.cond)
                else:
                    exposed |= set(statement.tnss)
                while True:
                    grown = exposed | _upward_exposed(loop_bodies, frozenset(exposed))
                    if grown == exposed:
                        break
                    exposed = grown
            case _:
                exposed -= get_definitions_in_stmt(statement)
                exposed |= get_variables_in_stmt(statement)
    return exposed


def fixpoint_inputs(
    loop: FixpointLoop, recomputed: Set[Alias] = frozenset()
) -> tuple[Alias, ...]:
    """The inputs of loop, sorted by name, without the aliases recomputed,
    which every iteration writes from the inputs before reading them."""
    writes = {
        alias
        for statement in nested_statements(loop.bodies)
        for alias in get_definitions_in_stmt(statement)
    }
    inputs = (_upward_exposed(loop.bodies) & writes) - recomputed
    return tuple(sorted(inputs, key=lambda alias: alias.name))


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
        self.inputs: FixpointInputs = {
            id(statement): fixpoint_inputs(statement, context.recomputed)
            for statement in nested_statements(program.body.bodies)
            if isinstance(statement, FixpointLoop)
        }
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
