"""Propagate copies X[idxs] = Y[idxs] across the control-flow graph, e.g.

    X[j] = D[j]
    E[j] = min(X[j], 1.0)

becomes E[j] = min(D[j], 1.0).

A forward dataflow analysis finds the copies available at each statement:
those which reach it along every path, with neither alias redefined since.
When the source of several copies is redefined, the copies still hold the
same values, so they become copies of the one recorded last, e.g.

    X_prev[i] = X[i]
    ...
    Y[i] = X[i]
    X[i] min= T[i]
    changed[] or= X[i] != X_prev[i]

reads Y in place of X_prev, which leaves the first copy dead.
Reads of the copy are then rewritten to read its source, unless the statement
writes the source, which would make it read the alias it writes. Returned
aliases are not rewritten. A copy between aliases of different formats
converts the format, so it is not propagated. Copies left dead are removed by
DeadCodeEliminationPass.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from finch.algebra import ffuncs
from finch.symbolic.dataflow import DataFlowAnalysis
from finch.tensor import FiberTensorFType

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    PointwiseCall,
    Einsum,
    Expression,
    Function,
    Node,
)
from ..core_analyze.liveness_analysis import get_definitions_in_stmt
from ..passes import Pass, GlamPassContext

# The copies available at a statement, mapping each copy to its source.
Copies = dict[Alias, Alias]


def _rename(expression: Expression, copies: Mapping[Alias, Alias]) -> Expression:
    match expression:
        case Access(tns, idxs):
            return Access(
                copies.get(tns, tns), tuple(_rename(idx, copies) for idx in idxs)
            )
        case PointwiseCall(op, args):
            return PointwiseCall(op, tuple(_rename(arg, copies) for arg in args))
        case _:
            return expression


def propagate(statement: Node, copies: Copies) -> Node:
    """Rewrite the reads of statement to read the sources of copies."""
    match statement:
        case Einsum() if statement.is_store:
            return statement
        case Einsum(op, tns, idxs, arg):
            # Don't make statement read the alias it writes.
            copies = {dst: src for dst, src in copies.items() if src != tns}
            return replace(statement, arg=_rename(arg, copies))
        case Expression():
            return _rename(statement, copies)
        case _:
            return statement


def _reroot(copies: Copies, source: Alias) -> Copies:
    """The copies once source is redefined: those of source become copies of
    the one recorded last, which a lone copy of source has none to become."""
    dsts = [dst for dst, src in copies.items() if src == source]
    kept = {dst: src for dst, src in copies.items() if src != source}
    if len(dsts) > 1:
        root = dsts[-1]
        kept.update((dst, root) for dst in dsts[:-1])
    return kept


def transfer_copies(
    statement: Node, copies: Copies, formats: Mapping[Alias, FiberTensorFType]
) -> Copies:
    """The copies available after statement, given those available before."""
    defined = get_definitions_in_stmt(statement)
    copies = {dst: src for dst, src in copies.items() if dst not in defined}
    for source in defined:
        copies = _reroot(copies, source)
    # Record a copy X[idxs] = Y[idxs].
    match statement:
        case Einsum(op, tns, idxs, Access(source, source_idxs)) if (
            op.val is ffuncs.overwrite
            and not statement.is_store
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

    def __init__(self, cfg, formats: Mapping[Alias, FiberTensorFType]):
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
    statements: list[Node], copies: Copies, formats: Mapping[Alias, FiberTensorFType]
) -> list[Node]:
    rewritten = []
    for statement in statements:
        statement = propagate(statement, copies)
        copies = transfer_copies(statement, copies, formats)
        rewritten.append(statement)
    return rewritten


class CopyPropagation(Pass[Function]):
    def run(self, program: Function, context: GlamPassContext) -> Function:
        formats = context.formats
        analysis = AvailableCopiesAnalysis(context.cfg, formats)
        analysis.analyze()
        propagated = context.cfg.map_blocks(
            lambda block: _propagate_block(
                block.statements, analysis.input_states[block.id], formats
            )
        )
        program = Function(
            program.name, program.args, Body(propagated.rebuild()))
        context.rebuild_cfg(program)
        return program
