"""Remove the custom constructors which DuplicateConstructorAnalysisPass finds
recompute an earlier one, and read the result of that one instead, e.g.

    G_T_1 = transpose(G)
    G_T_2 = transpose(G)
    A[j] min= B[i] + G_T_1[j, i]
    C[j] min= B[i] + G_T_2[j, i]

becomes

    G_T_1 = transpose(G)
    A[j] min= B[i] + G_T_1[j, i]
    C[j] min= B[i] + G_T_1[j, i]

Every read of a duplicate is renamed, sizes and the arguments of custom
constructors included.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from ...ir.core_nodes import (
    Access,
    Alias,
    Allocation,
    Body,
    Call,
    CustomConstructor,
    Einsum,
    Expression,
    Function,
    IndexAssign,
    Node,
)
from ..core_analyze.duplicate_constructors import DuplicateConstructorAnalysisPass
from ..passes import GlamPassContext, Pass


def rename(expression: Expression, renames: Mapping[Alias, Alias]) -> Expression:
    match expression:
        case Alias():
            return renames.get(expression, expression)
        case Access(tns, idxs):
            return Access(
                renames.get(tns, tns), tuple(rename(idx, renames) for idx in idxs)
            )
        case Call(op, args):
            return Call(op, tuple(rename(arg, renames) for arg in args))
        case _:
            return expression


def rename_reads(statement: Node, renames: Mapping[Alias, Alias]) -> Node:
    """statement, reading the aliases renames maps instead of its keys."""
    match statement:
        case Einsum(_, _, _, arg):
            return replace(statement, arg=rename(arg, renames))
        case Allocation(_, args) | CustomConstructor(_, _, args):
            return replace(statement, args=tuple(rename(arg, renames) for arg in args))
        case IndexAssign(_, idxs, val):
            return replace(
                statement,
                idxs=tuple(rename(idx, renames) for idx in idxs),
                val=rename(val, renames),
            )
        case Expression():
            return rename(statement, renames)
        case _:
            return statement


def eliminate(statements: list[Node], duplicates: Mapping[Alias, Alias]) -> list[Node]:
    return [
        rename_reads(statement, duplicates)
        for statement in statements
        if not (isinstance(statement, CustomConstructor) and statement.tns in duplicates)
    ]


class DuplicateConstructorElimination(Pass[Function]):
    """Pass that removes the custom constructors which duplicate an earlier
    one."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        duplicates = context.get_result(DuplicateConstructorAnalysisPass)
        if not duplicates:
            return program
        cfg = context.cfg.map_blocks(
            lambda block: eliminate(block.statements, duplicates)
        )
        program = Function(program.name, program.args, Body(cfg.rebuild()))
        context.rebuild_cfg(program)
        return program
