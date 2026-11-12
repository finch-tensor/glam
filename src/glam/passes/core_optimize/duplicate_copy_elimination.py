"""Remove the copies which DuplicateCopiesAnalysisPass finds another alias
already holds wherever they are read, and read that alias instead, e.g.

    while changed[]
        Y[i] = X[i]
        P[i] = where(active[i] != inf, X[i], P[i])
        X[i] min= R[i]
        changed[] or= X[i] != Y[i]
    end

becomes

    while changed[]
        P[i] = where(active[i] != inf, X[i], P[i])
        X[i] min= R[i]
        changed[] or= X[i] != P[i]
    end

The creation of the copy is left for DeadCodeEliminationPass.
"""

from __future__ import annotations

from collections.abc import Mapping

from ...ir.core_nodes import Alias, Body, Einsum, Function, Node
from ..core_analyze.duplicate_copies import DuplicateCopiesAnalysisPass
from ..passes import GlamPassContext, Pass
from ..utils import rename_reads


def eliminate(statements: list[Node], duplicates: Mapping[Alias, Alias]) -> list[Node]:
    return [
        rename_reads(statement, duplicates)
        for statement in statements
        if not (
            isinstance(statement, Einsum)
            and not statement.is_store
            and statement.tns in duplicates
        )
    ]


class DuplicateCopyElimination(Pass[Function]):
    """Pass that removes the copies whose value another alias holds wherever
    they are read."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        duplicates = context.get_result(DuplicateCopiesAnalysisPass)
        if not duplicates:
            return program
        cfg = context.cfg.map_blocks(
            lambda block: eliminate(block.statements, duplicates)
        )
        program = Function(program.name, program.args, Body(cfg.rebuild()))
        context.rebuild_cfg(program)
        return program
