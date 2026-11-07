"""Hoist the operands of push-pull candidates which are not accesses into
tensors of their own, so each candidate is A[out] f= g(B1, B2, ...) and the
cost of each operand is the cost of a tensor, e.g. the BFS frontier update

    frontier[j] or= frontier[i] and G[i, j] and not visited[j]

becomes

    unvisited = Tensor(size(visited, 0))
    unvisited[j] = not visited[j]
    frontier[j] or= frontier[i] and G[i, j] and unvisited[j]

where unvisited is Dense, holding not false, the identity of and. A statement
is only rewritten when it is then a candidate of PushPullAnalysisPass. The
definitions of the hoisted tensors hold the g of the statement reading them
under PUSH_PULL_OPERAND, so InlinePushPullBooleanOperands can inline those of
booleans back once they are costed.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from finch.algebra import ffuncs
from finch.symbolic import gensym

from ...ir.core_nodes import (
    Access,
    Alias,
    Allocation,
    Body,
    Call,
    Einsum,
    Expression,
    FixpointLoop,
    Function,
    IfElse,
    Index,
    Literal,
    Node,
    While,
)
from ...ir.formats import fiber_ftype
from ..core_analyze.loop_dependence_analysis import LoopDependenceAnalysisPass
from ..core_analyze.push_pull_analysis import (
    PUSH_PULL_TRANSPOSES,
    flatten_operands,
    is_reduction_in_loop,
    operand_fill,
    statement_orders,
)
from ..passes import Pass, GlamPassContext
from ..utils import define_extent, expression_accesses, expression_idxs

# The metadata key of the einsums which define hoisted operands, holding the g
# of the statement which reads them.
PUSH_PULL_OPERAND = "push_pull_operand"


def _replace(expression: Expression, old: Expression, new: Expression) -> Expression:
    """expression with each occurrence of old replaced by new."""
    if expression == old:
        return new
    if isinstance(expression, Call):
        return replace(
            expression, args=tuple(_replace(arg, old, new) for arg in expression.args)
        )
    return expression


def _hoisted_operands(statement: Einsum) -> tuple[Expression, ...]:
    """The operands of statement which read an index but are not accesses."""
    return tuple(
        dict.fromkeys(
            operand
            for operand in flatten_operands(statement.arg)
            if expression_idxs(operand) and not isinstance(operand, Access)
        )
    )


class NormalizePushPullOperands(Pass[Function]):
    """Pass that hoists the operands of push-pull candidates which are not
    accesses."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.loop_dependence = context.get_result(LoopDependenceAnalysisPass)
        self.formats = context.formats
        names = context.metadata.get(PUSH_PULL_TRANSPOSES)
        self.candidates = None if names is None else frozenset(names)
        self.changed = False
        bodies = self._rewrite(program.body.bodies)
        if not self.changed:
            return program
        program = replace(program, body=Body(bodies))
        context.rebuild_cfg(program)
        return program

    def _rewrite(self, bodies: tuple[Node, ...]) -> tuple[Node, ...]:
        statements: list[Node] = []
        for statement in bodies:
            match statement:
                case While(_, loop_bodies) | FixpointLoop(_, loop_bodies):
                    rewritten = self._rewrite(loop_bodies)
                    statements.append(replace(statement, bodies=rewritten))
                case IfElse(_, if_bodies, else_bodies):
                    statements.append(
                        replace(
                            statement,
                            if_bodies=self._rewrite(if_bodies),
                            else_bodies=self._rewrite(else_bodies),
                        )
                    )
                case Einsum() if is_reduction_in_loop(statement, self.loop_dependence):
                    statements.extend(self._normalize(statement))
                case _:
                    statements.append(statement)
        return tuple(statements)

    def _normalize(self, statement: Einsum) -> list[Node]:
        """statement with its operands which are not accesses hoisted, after
        their definitions, or statement alone if it would not be a candidate
        or has no such operands."""
        operands = _hoisted_operands(statement)
        fills = [operand_fill(operand, self.formats) for operand in operands]
        if not operands or any(fill is None for fill in fills):
            return [statement]
        formats = dict(self.formats)
        arg = statement.arg
        hoisted = []
        for operand, fill in zip(operands, fills):
            idxs = expression_idxs(operand)
            tns = Alias(gensym("push_pull_operand"))
            formats[tns] = fiber_ftype(("Dense",) * len(idxs), fill)
            arg = _replace(arg, operand, Access(tns, idxs))
            hoisted.append((tns, idxs, operand))
        rewritten = replace(statement, arg=arg)
        loop_dependent = self.loop_dependence.get_loop_dependent_args(statement) | {
            tns for tns, _, _ in hoisted
        }
        found = statement_orders(rewritten, loop_dependent, formats, self.candidates)
        if found is None:
            return [statement]
        self.changed = True
        g = statement.arg.op.val
        statements: list[Node] = []
        for tns, idxs, operand in hoisted:
            self.formats[tns] = formats[tns]
            statements.extend(self._define(tns, idxs, operand, g))
        statements.append(rewritten)
        return statements

    def _define(
        self, tns: Alias, idxs: tuple[Index, ...], operand: Expression, g: Any
    ) -> list[Node]:
        """The statements which create tns with the extents of the indices
        operand reads and define it as operand, read by g, e.g.

            #init_arg[] = size(visited, 0)
            unvisited = Tensor(#init_arg[])
            unvisited[j] = not visited[j]
        """
        statements: list[Node] = []
        extents = []
        accesses = expression_accesses(operand)
        for idx in idxs:
            access = next(a for a in accesses if idx in a.idxs)
            level = access.idxs.index(idx)
            extent, scalar = define_extent(access.tns, level, self.formats)
            statements.append(extent)
            extents.append(scalar)
        statements.append(Allocation(tns, tuple(extents)))
        statements.append(
            Einsum(
                Literal(ffuncs.overwrite),
                tns,
                idxs,
                operand,
                metadata=((PUSH_PULL_OPERAND, g),),
            )
        )
        return statements
