"""Inline pointwise intermediates that a kernel block defines and reads
exactly once, e.g.

    X[j] = D[j] + 1
    E[j] = min(X[j], D[j])

becomes E[j] = min(D[j] + 1, D[j]).

X[idxs] = arg is inlined when arg has exactly the indices idxs, X appears
only there and in one later read X[idxs], and nothing in between overwrites
what arg reads. Intermediates which reduce are left in place: they need a
loop nest of their own.
"""

from __future__ import annotations

from collections.abc import Set
from dataclasses import replace

from ...ir.core_nodes import Access, Alias, Body, Einsum, Function
from ..cfg_builder import CoreCFGBuilder
from ..core_analyze.liveness_analysis import LivenessAnalysisPass
from ..passes import Pass, GlamPassContext
from ..utils import Statements, expression_idxs, single_reader, substitute


def _inline_one(bodies: Statements, live_out: Set[Alias]) -> Statements | None:
    for k, definition in enumerate(bodies):
        # Avoid inlining index assignments, broadcasts and reductions.
        if not isinstance(definition, Einsum):
            continue
        if set(expression_idxs(definition.arg)) != set(definition.idxs):
            continue
        m = single_reader(bodies, live_out, k)
        if m is None:
            continue
        reader = bodies[m]
        access = Access(definition.tns, definition.idxs)
        inlined = replace(reader, arg=substitute(reader.arg, access, definition.arg))
        return tuple(
            inlined if n == m else body for n, body in enumerate(bodies) if n != k
        )
    return None


def inline_single_read_intermediates(
    bodies: Statements, live_out: Set[Alias]
) -> Statements:
    while (inlined := _inline_one(bodies, live_out)) is not None:
        bodies = inlined
    return bodies


class InlineSingleReadIntermediatesPass(Pass[Function]):
    def run(self, program: Function, context: GlamPassContext) -> Function:
        cfg = context.cfg
        live_out = context.get_result(LivenessAnalysisPass)
        rewritten = cfg.map_blocks(
            lambda block: (
                list(
                    inline_single_read_intermediates(
                        tuple(block.statements), live_out[block.id]
                    )
                )
                if CoreCFGBuilder.is_kernel_block(block)
                else block.statements
            )
        )
        program = Function(cfg.name, cfg.args, Body(rewritten.rebuild()))
        context.rebuild_cfg(program)
        return program
