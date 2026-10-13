"""Find the masks of each Einsum of a kernel block.

The masks are stored in the MASKS metadata of the Einsum, and are inserted
around its loops when it is lowered to Finch Notation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from finch.algebra import TensorFType

from ...ir.core_nodes import Alias, Body, Function
from ..cfg_builder import CoreCFGBuilder
from ..passes import GlamPassContext, Pass
from ..utils import Statements, get_op_from_einsum
from .einsum_interpreter import einsum_masks
from .ftype_analysis import FTypeAnalysisPass
from .reduction_init_analysis import ReductionInitAnalysis

MASKS = "masks"


def identify_masks(
    bodies: Statements, inits: tuple[Any, ...], ftypes: Mapping[Alias, TensorFType]
) -> Statements:
    """The statements of a kernel block, each annotated with its masks."""
    return tuple(
        replace(
            body,
            metadata=(
                *((key, val) for key, val in body.metadata if key != MASKS),
                (
                    MASKS,
                    einsum_masks(
                        body, get_op_from_einsum(body, init, ftypes), ftypes
                    ),
                ),
            ),
        )
        for body, init in zip(bodies, inits, strict=True)
    )


class IdentifyMasksPass(Pass[Function]):
    """Pass that annotates each Einsum of each kernel block with its masks.
    Masks depend on fills, so ReductionInitAnalysis and FTypeAnalysisPass must
    run first."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        block_inits = context.get_result(ReductionInitAnalysis)
        block_ftypes = context.get_result(FTypeAnalysisPass)
        cfg = context.cfg
        rewritten = cfg.map_blocks(
            lambda block: (
                list(
                    identify_masks(
                        tuple(block.statements),
                        block_inits[block.id],
                        block_ftypes[block.id],
                    )
                )
                if CoreCFGBuilder.is_kernel_block(block)
                else block.statements
            )
        )
        program = Function(cfg.name, cfg.args, Body(rewritten.rebuild()))
        context.rebuild_cfg(program)
        return program
