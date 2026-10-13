"""Remove statements whose result is never read, e.g. the copy left by
CopyPropagation in

    X[j] = D[j]
    E[j] = min(D[j], 1.0)
    return E

A statement is dead when the alias it writes is not live after it. Liveness
is recomputed until nothing more is removed, so chains of dead statements
spanning blocks are removed too. The formats of the aliases no statement
uses anymore are removed with them.
"""

from __future__ import annotations

from collections.abc import Set

from ...ir.core_nodes import (
    Alias,
    Body,
    Einsum,
    Function,
    IndexAssign,
    Initialize,
    Node,
)
from ..core_analyze.liveness_analysis import (
    LivenessAnalysis,
    get_definitions_in_stmt,
    get_variables_in_stmt,
)
from ..passes import Pass, GlamPassContext


def remove_dead_statements(statements: list[Node], live_out: Set[Alias]) -> list[Node]:
    """Remove the statements of a block whose result is not live, given the
    aliases live at the end of the block."""
    live = set(live_out)
    kept = []
    for statement in reversed(statements):
        if (
            isinstance(statement, Einsum | IndexAssign | Initialize)
            and statement.tns not in live
        ):
            continue
        live -= get_definitions_in_stmt(statement)
        live |= get_variables_in_stmt(statement)
        kept.append(statement)
    return kept[::-1]


def _used_formats(program: Function, context: GlamPassContext) -> tuple:
    """The formats of program's arguments and of the aliases it uses."""
    used = set(program.args)
    for block in context.cfg.blocks.values():
        for statement in block.statements:
            used |= get_variables_in_stmt(statement)
            used |= get_definitions_in_stmt(statement)
    return tuple((alias, fmt) for alias, fmt in program.formats if alias in used)


class DeadCodeEliminationPass(Pass[Function]):
    def run(self, program: Function, context: GlamPassContext) -> Function:
        while True:
            liveness = LivenessAnalysis(context.cfg)
            liveness.analyze()
            # In a backward analysis the input state holds at the end of the block.
            cleaned = context.cfg.map_blocks(
                lambda block: remove_dead_statements(
                    block.statements, liveness.input_states[block.id]
                )
            )
            body = Body(cleaned.rebuild())
            if body == program.body:
                break
            program = Function(program.name, program.args, body, program.formats)
            context.rebuild_cfg(program)
        formats = _used_formats(program, context)
        if formats != program.formats:
            program = Function(program.name, program.args, program.body, formats)
            context.rebuild_cfg(program)
        return program
