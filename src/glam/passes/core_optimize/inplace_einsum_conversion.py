"""Fold reductions into the alias they update with InplaceEinsums.

A kernel block of the form

    T[idxs] op= arg
    X[idxs] = op(X[idxs], T[idxs])

where T is read only there folds arg into X with op, so it becomes
X[idxs] <<op>>= arg. A reduction starts from the identity of op, so combining
X with it is the same as folding arg into X.
"""

from __future__ import annotations

from collections.abc import Set

from finch.algebra import ffuncs, is_commutative

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    Call,
    Einsum,
    Function,
    InplaceEinsum,
    Literal,
)
from ..cfg_builder import CoreCFGBuilder
from ..core_analyze.liveness_analysis import LivenessAnalysisPass
from ..passes import Pass, PassContext
from ..utils import Statements, reduced_idxs, single_reader


def _fold(definition: Einsum, reader: Einsum) -> InplaceEinsum | None:
    op = definition.op.val
    if op is ffuncs.overwrite or not reduced_idxs(definition):
        return None
    lhs = Access(reader.tns, reader.idxs)
    reduction = Access(definition.tns, definition.idxs)
    match reader.arg:
        case Call(Literal(map_op), (first, second)) if map_op is op:
            if (first, second) == (lhs, reduction) or (
                (first, second) == (reduction, lhs) and is_commutative(op.ftype)
            ):
                return InplaceEinsum(
                    definition.op, reader.tns, reader.idxs, definition.arg
                )
    return None


def _convert_one(bodies: Statements, live_out: Set[Alias]) -> Statements | None:
    for k, definition in enumerate(bodies):
        if not isinstance(definition, Einsum):
            continue
        m = single_reader(bodies, live_out, k)
        if m is None or not isinstance(bodies[m], Einsum):
            continue
        folded = _fold(definition, bodies[m])
        if folded is None:
            continue
        return tuple(
            folded if n == m else body for n, body in enumerate(bodies) if n != k
        )
    return None


def convert_inplace_einsums(bodies: Statements, live_out: Set[Alias]) -> Statements:
    while (converted := _convert_one(bodies, live_out)) is not None:
        bodies = converted
    return bodies


class InplaceEinsumConversionPass(Pass[Function]):
    def run(self, program: Function, context: PassContext) -> Function:
        cfg = context.cfg
        live_out = context.get_result(LivenessAnalysisPass)
        rewritten = cfg.map_blocks(
            lambda block: (
                list(
                    convert_inplace_einsums(tuple(block.statements), live_out[block.id])
                )
                if CoreCFGBuilder.is_kernel_block(block)
                else block.statements
            )
        )
        program = Function(cfg.name, cfg.args, Body(rewritten.rebuild()))
        context.rebuild_cfg(program)
        return program
