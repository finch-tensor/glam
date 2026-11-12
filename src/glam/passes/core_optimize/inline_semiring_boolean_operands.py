"""Inline the operands of booleans NormalizeSemiringEinsums hoisted, once
InsertPushPullTraversal and FormatSwapping have costed them, so none is
computed.

A hoisted T[idxs] = e(X[idxs]) of a boolean X holds e(true) where X stores
true and e(false) elsewhere. Where it holds the annihilator of the g of the
statement reading it, the statement is skipped, so a sparse level of T costs
the positions X stores there when e(true) is not the annihilator, and the
extent of the level less those when e(false) is not. A dense level costs its
extent. The reads of T are replaced by e(X[idxs]), and each size of T the
costs read is bound to its cost instead, e.g. for unvisited[j] = not
visited[j] of the BFS frontier update

    visited_size = size(visited, 0)
    visited_stored = stored(visited, 0)
    unvisited_size[] = visited_size[] - visited_stored[]
    push_pull_cost_0[] = max(min(unvisited_size[], G_T_size[]), 1) * ...
    if push_pull_condition[]
        frontier[j] or= frontier[i] and G_T[j, i] and not visited[j]
    ...
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
from finch.algebra import TensorFType, ffuncs, is_annihilator, np_dtype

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
    Literal,
    Node,
    While,
    FunctionCall,
    SIZE,
)
from ...ir.formats import level_names
from ..core_normalize.normalize_semiring_einsums import SEMIRING_OPERAND, evaluate_at
from ..passes import Pass, GlamPassContext
from ..utils import (
    define_extent,
    expression_accesses,
    nested_statements,
    scalar_format,
    substitute,
)
from .semiring_cost import stored_count


def boolean_operand(
    statement: Node, formats: Mapping[Alias, TensorFType]
) -> Access | None:
    """The access X[idxs] of a boolean X which statement, a hoisted
    T[idxs] = e(X[idxs]) of literals and X[idxs], reads."""
    if not isinstance(statement, Einsum) or not statement.get_metadata(
        SEMIRING_OPERAND
    ):
        return None
    accesses = set(expression_accesses(statement.arg))
    if len(accesses) != 1:
        return None
    (access,) = accesses
    if access.idxs != statement.idxs or evaluate_at(statement.arg, access, False) is None:
        return None
    if np_dtype(formats[access.tns].element_type) != np.bool_:
        return None
    return access


class InlineSemiringBooleanOperands(Pass[Function]):
    """Pass that inlines the hoisted operands of booleans of semiring
    einsums and costs them by the positions their booleans store."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.formats = context.formats
        self.hoisted = {
            statement.tns
            for statement in nested_statements(program.body.bodies)
            if boolean_operand(statement, self.formats) is not None
        }
        if not self.hoisted:
            return program
        # The definition of each hoisted operand and the costs of its levels
        # are those of the last definition visited, as FormatSwapping defines
        # an operand in each branch on the buffer holding its boolean, before
        # the statements of the branch reading it.
        self.operands: dict[Alias, tuple[Einsum, Access]] = {}
        self.costs: dict[tuple[Alias, int], Expression] = {}
        program = replace(program, body=Body(self._rewrite(program.body.bodies)))
        for tns in self.hoisted:
            del self.formats[tns]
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
                case FunctionCall(tns, _, _) if (
                    statement.is_allocation and tns in self.hoisted
                ):
                    pass
                case FunctionCall(extent, Literal(name), (Alias() as tns, Literal(level))) if (
                    name == SIZE and tns in self.operands
                ):
                    cost = self.costs[tns, level]
                    self.formats[extent] = scalar_format(cost, self.formats)
                    statements.append(
                        Einsum(Literal(ffuncs.overwrite), extent, (), cost)
                    )
                case Einsum() if statement.is_store:
                    statements.append(statement)
                case Einsum(_, tns, _, _) if tns in self.hoisted:
                    access = boolean_operand(statement, self.formats)
                    self.operands[tns] = (statement, access)
                    statements.extend(self._cost(tns))
                case Einsum(_, _, _, arg):
                    statements.append(replace(statement, arg=self._inline(arg)))
                case _:
                    statements.append(statement)
        return tuple(statements)

    def _cost(self, tns: Alias) -> list[Node]:
        """The statements which count the positions each sparse level of the
        boolean tns reads stores, in place of the definition of tns. The cost
        of each level of tns is recorded."""
        definition, access = self.operands[tns]
        g = definition.get_metadata(SEMIRING_OPERAND)
        live_true, live_false = (
            not is_annihilator(g.ftype, evaluate_at(definition.arg, access, value))
            for value in (True, False)
        )
        source = access.tns
        statements: list[Node] = []
        for level, name in enumerate(level_names(self.formats[source])):
            if not (live_true or live_false) and name != "Dense":
                self.costs[tns, level] = Literal(0)
                continue
            if live_true and not live_false and name != "Dense":
                call, count = stored_count(source, level, self.formats)
                statements.append(call)
                self.costs[tns, level] = count
                continue
            definition, extent = define_extent(
                source, level, self.formats, f"{source.name}_size"
            )
            statements.append(definition)
            if name == "Dense" or live_true:
                self.costs[tns, level] = extent
                continue
            call, count = stored_count(source, level, self.formats)
            statements.append(call)
            self.costs[tns, level] = PointwiseCall(Literal(ffuncs.sub), (extent, count))
        return statements

    def _inline(self, expression: Expression) -> Expression:
        """expression reading e(X[idxs]) for each hoisted T[idxs] = e(X[idxs])."""
        match expression:
            case Access(tns, idxs) if tns in self.operands:
                definition, access = self.operands[tns]
                return substitute(definition.arg, access, Access(access.tns, idxs))
            case PointwiseCall(_, args):
                return replace(
                    expression, args=tuple(self._inline(arg) for arg in args)
                )
            case _:
                return expression
