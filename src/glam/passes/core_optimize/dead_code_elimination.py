"""Remove Einsums whose result is never read, e.g. the copy left by
CopyPropagation in

    X[j] = D[j]
    E[j] = min(D[j], 1.0)
    return E

A statement is dead when the alias it writes is not live after it. Liveness
is recomputed until nothing more is removed, so chains of dead statements
spanning blocks are removed too.

An Initialize also declares the format of its alias, so it is only removed
once no other statement uses the alias.
"""

from __future__ import annotations

from collections.abc import Set

from ...ir.core_nodes import Alias, Body, Einsum, Function, IndexAssign, Initialize, Node
from ..core_analyze.liveness_analysis import (
    LivenessAnalysis,
    get_definitions_in_stmt,
    get_variables_in_stmt,
)
from ..passes import Pass, GlamPassContext


def remove_dead_statements(statements: list[Node], live_out: Set[Alias]) -> list[Node]:
    """Remove the Einsums of a block whose result is not live, given the
    aliases live at the end of the block."""
    live = set(live_out)
    kept = []
    for statement in reversed(statements):
        if isinstance(statement, Einsum | IndexAssign) and statement.tns not in live:
            continue
        live -= get_definitions_in_stmt(statement)
        live |= get_variables_in_stmt(statement)
        kept.append(statement)
    return kept[::-1]


def _used_aliases(statements: list[Node]) -> set[Alias]:
    used: set[Alias] = set()
    for statement in statements:
        used |= get_variables_in_stmt(statement)
        if not isinstance(statement, Initialize):
            used |= get_definitions_in_stmt(statement)
    return used


def remove_unused_initializations(context: GlamPassContext) -> list[Node]:
    """The statements of the program without the Initializes of aliases no
    other statement uses."""
    statements = [
        statement
        for block in context.cfg.blocks.values()
        for statement in block.statements
    ]
    while True:
        used = _used_aliases(statements)
        kept = [
            statement
            for statement in statements
            if not isinstance(statement, Initialize) or statement.tns in used
        ]
        if len(kept) == len(statements):
            break
        statements = kept
    kept_ids = {id(statement) for statement in statements}
    cleaned = context.cfg.map_blocks(
        lambda block: [
            statement for statement in block.statements if id(statement) in kept_ids
        ]
    )
    return list(cleaned.rebuild())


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
            program = Function(program.name, program.args, body, program.arg_formats)
            context.rebuild_cfg(program)
        body = Body(tuple(remove_unused_initializations(context)))
        if body == program.body:
            return program
        program = Function(program.name, program.args, body, program.arg_formats)
        context.rebuild_cfg(program)
        return program
