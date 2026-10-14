"""Find the masks of each Einsum of a kernel block.

The masks are stored in the MASKS metadata of the Einsum, and are inserted
around its loops when it is lowered to Finch Notation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from finch.algebra import TensorFType

from ...ir.core_nodes import Alias, Body, Einsum, Function
from ..cfg_builder import CoreCFGBuilder
from ..passes import GlamPassContext, Pass
from ..utils import Statements, get_op_from_einsum, reduction_init
from .einsum_interpreter import einsum_masks
from .format_resolution import runtime_ftypes

MASKS = "masks"


def identify_masks(
    bodies: Statements, ftypes: Mapping[Alias, TensorFType]
) -> Statements:
    """The statements of a kernel block, each Einsum annotated with its
    masks."""
    return tuple(
        replace(
            body,
            metadata=(
                *((key, val) for key, val in body.metadata if key != MASKS),
                (
                    MASKS,
                    einsum_masks(
                        body,
                        get_op_from_einsum(body, reduction_init(body, ftypes), ftypes),
                        ftypes,
                    ),
                ),
            ),
        )
        if isinstance(body, Einsum)
        else body
        for body in bodies
    )


class IdentifyMasksPass(Pass[Function]):
    """Pass that annotates each Einsum of each kernel block with its masks.
    Masks depend on fills, so it needs the runtime arguments and the result
    of ScalarFormatAnalysis."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        ftypes = runtime_ftypes(program, context)
        cfg = context.cfg
        rewritten = cfg.map_blocks(
            lambda block: (
                list(identify_masks(tuple(block.statements), ftypes))
                if CoreCFGBuilder.is_kernel_block(block)
                else block.statements
            )
        )
        program = Function(cfg.name, cfg.args, Body(rewritten.rebuild()))
        context.rebuild_cfg(program)
        return program
