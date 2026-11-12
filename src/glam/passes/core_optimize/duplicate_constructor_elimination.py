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

from ...ir.core_nodes import (
    Alias,
    Body,
    Function,
    Node,
    FunctionCall,
)
from ..core_analyze.duplicate_constructors import DuplicateConstructorAnalysisPass
from ..passes import GlamPassContext, Pass
from ..utils import rename_reads


def eliminate(statements: list[Node], duplicates: Mapping[Alias, Alias]) -> list[Node]:
    return [
        rename_reads(statement, duplicates)
        for statement in statements
        if not (
            isinstance(statement, FunctionCall)
            and not statement.is_allocation
            and statement.tns in duplicates
        )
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
