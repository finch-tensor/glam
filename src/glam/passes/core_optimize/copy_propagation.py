"""Propagate copies X[idxs] = Y[idxs] across the control-flow graph, e.g.

    X[j] = D[j]
    E[j] = min(X[j], 1.0)

becomes E[j] = min(D[j], 1.0).

A forward dataflow analysis finds the copies available at each statement:
those which reach it along every path, with neither alias redefined since.
Reads of the copy are then rewritten to read its source, unless the statement
writes the source, which would make it read the alias it writes. Returned
aliases are not rewritten. A copy between aliases of different formats
converts the format, so it is not propagated. Copies left dead are removed by
DeadCodeEliminationPass.
"""

from __future__ import annotations

from collections.abc import Mapping

from finch.algebra import ffuncs
from finch.symbolic.dataflow import DataFlowAnalysis

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    Call,
    Einsum,
    Expression,
    Function,
    Node,
    TensorFormat,
)
from ..core_analyze.liveness_analysis import get_definitions_in_stmt
from ..passes import Pass, GlamPassContext
from ..utils import static_formats

# The copies available at a statement, mapping each copy to its source.
Copies = dict[Alias, Alias]


def _rename(expression: Expression, copies: Mapping[Alias, Alias]) -> Expression:
    match expression:
        case Access(tns, idxs):
            return Access(
                copies.get(tns, tns), tuple(_rename(idx, copies) for idx in idxs)
            )
        case Call(op, args):
            return Call(op, tuple(_rename(arg, copies) for arg in args))
        case _:
            return expression


def propagate(statement: Node, copies: Copies) -> Node:
    """Rewrite the reads of statement to read the sources of copies."""
    match statement:
        case Einsum(op, tns, idxs, arg):
            # Don't make statement read the alias it writes.
            copies = {dst: src for dst, src in copies.items() if src != tns}
            return Einsum(op, tns, idxs, _rename(arg, copies))
        case Expression():
            return _rename(statement, copies)
        case _:
            return statement


def transfer_copies(
    statement: Node, copies: Copies, formats: Mapping[Alias, TensorFormat]
) -> Copies:
    """The copies available after statement, given those available before."""
    defined = get_definitions_in_stmt(statement)
    copies = {
        dst: src
        for dst, src in copies.items()
        if dst not in defined and src not in defined
    }
    # Record a copy X[idxs] = Y[idxs].
    match statement:
        case Einsum(op, tns, idxs, Access(source, source_idxs)) if (
            op.val is ffuncs.overwrite
            and source != tns
            and source_idxs == idxs
            and len(set(idxs)) == len(idxs)
            and formats[tns] == formats[source]
        ):
            copies[tns] = source
    return copies


class AvailableCopiesAnalysis(DataFlowAnalysis):
    """Forward dataflow analysis that computes the copies available on entry
    to each basic block."""

    def __init__(self, cfg, formats: Mapping[Alias, TensorFormat]):
        self.formats = formats
        super().__init__(cfg)

    def stmt_str(self, stmt: Node, state: Copies) -> str:
        copies = ", ".join(f"{dst} = {src}" for dst, src in state.items())
        return f"Copies: {{{copies}}} | Stmt: {stmt}"

    def transfer(self, stmts: list[Node], state: Copies) -> Copies:
        for statement in stmts:
            # Statements are rewritten before they are analyzed, so copies
            # of copies record the original source.
            state = transfer_copies(propagate(statement, state), state, self.formats)
        return state

    def join(self, state_1: Copies, state_2: Copies) -> Copies:
        return {
            dst: src for dst, src in state_1.items() if state_2.get(dst) == src
        }

    def direction(self) -> str:
        return "forward"


def _propagate_block(
    statements: list[Node], copies: Copies, formats: Mapping[Alias, TensorFormat]
) -> list[Node]:
    rewritten = []
    for statement in statements:
        statement = propagate(statement, copies)
        copies = transfer_copies(statement, copies, formats)
        rewritten.append(statement)
    return rewritten


class CopyPropagation(Pass[Function]):
    def run(self, program: Function, context: GlamPassContext) -> Function:
        formats = static_formats(program)
        analysis = AvailableCopiesAnalysis(context.cfg, formats)
        analysis.analyze()
        propagated = context.cfg.map_blocks(
            lambda block: _propagate_block(
                block.statements, analysis.input_states[block.id], formats
            )
        )
        program = Function(
            program.name, program.args, Body(propagated.rebuild()), program.arg_formats
        )
        context.rebuild_cfg(program)
        return program
