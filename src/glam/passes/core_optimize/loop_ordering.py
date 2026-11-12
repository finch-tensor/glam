"""Choose the order of the loops of each Einsum of a kernel block.

The order is stored in the LOOP_ORDER metadata of the Einsum, outermost loop
first, and covers the indices it writes followed by those it reduces over.
Loops are ordered so every read, and if possible the write, visits its
indices in storage order.
"""

from __future__ import annotations

from dataclasses import replace

from finch.autoschedule.loop_orderer import CycleInFields, toposort

from ...ir.core_nodes import Body, Einsum, Function, Index
from ..passes import Pass, GlamPassContext
from ..utils import Statements, expression_accesses, expression_idxs

LOOP_ORDER = "loop_order"


def loop_order(statement: Einsum) -> tuple[Index, ...]:
    idxs = (
        *statement.idxs,
        *(idx for idx in expression_idxs(statement.arg) if idx not in statement.idxs),
    )
    # An order chosen by an earlier pass, e.g. InsertPushPullTraversal, is kept.
    chosen = statement.get_metadata(LOOP_ORDER)
    if chosen is not None and sorted(chosen) == sorted(idxs):
        return chosen
    reads = [list(access.idxs) for access in expression_accesses(statement.arg)]
    singletons = [[idx] for idx in idxs]
    # Dense outputs may be written in any order, but reads which conflict are
    # left for Finch to handle.
    for chains in ([*reads, list(statement.idxs)], reads):
        try:
            return tuple(toposort([*chains, *singletons]))
        except CycleInFields:
            continue
    return idxs


def order_loops(bodies: Statements) -> Statements:
    """The statements of a kernel block, each Einsum annotated with its loop
    order."""
    return tuple(
        replace(
            body,
            metadata=(
                *((key, val) for key, val in body.metadata if key != LOOP_ORDER),
                (LOOP_ORDER, loop_order(body)),
            ),
        )
        if isinstance(body, Einsum) and not body.is_store
        else body
        for body in bodies
    )


class LoopOrderingPass(Pass[Function]):
    """Pass that annotates each Einsum of each kernel block with the order of
    its loops. It must run after the passes which rewrite kernel blocks."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        cfg = context.cfg
        rewritten = cfg.map_blocks(
            lambda block: (
                list(order_loops(tuple(block.statements)))
                if cfg.is_kernel_block(block)
                else block.statements
            )
        )
        program = Function(cfg.name, cfg.args, Body(rewritten.rebuild()))
        context.rebuild_cfg(program)
        return program
