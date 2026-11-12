"""Find the Einsums of each kernel block which write every entry of a dense
tensor.

Such an Einsum need not set its tensor to the fill before its loops, as the
loops replace every entry anyway. The FULL_OVERWRITE metadata of the Einsum
marks it, and the notation lowerer thaws its tensor instead of declaring it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from finch.algebra import TensorFType
from finch.tensor import DenseLevelFType, ElementLevelFType, FiberTensorFType

from ...ir.core_nodes import Alias, Body, Einsum, Function
from ...ir.operators import argmin
from ..passes import GlamPassContext, Pass
from ..utils import Statements, expression_accesses, masked_write, reduced_idxs
from .identify_masks import MASKS

FULL_OVERWRITE = "full_overwrite"


def is_dense(fmt: TensorFType | None) -> bool:
    """Whether fmt stores every entry: Dense levels around an Element level."""
    if not isinstance(fmt, FiberTensorFType):
        return False
    lvl = fmt.lvl_t
    while isinstance(lvl, DenseLevelFType):
        lvl = lvl.lvl_t
    return isinstance(lvl, ElementLevelFType)


def is_full_overwrite(
    statement: Einsum, ftypes: Mapping[Alias, TensorFType]
) -> bool:
    """Whether statement writes every entry of its dense tensor, without
    reading the tensor's old values. Its loops must visit every entry: it is
    pointwise, has no masks, and every tensor it indexes is dense, so no
    sparse level narrows the loops."""
    return (
        is_dense(ftypes.get(statement.tns))
        and statement.op.val is not argmin
        and not statement.is_inplace
        and not reduced_idxs(statement)
        and masked_write(statement) is None
        and not statement.get_metadata(MASKS, ())
        and all(
            not access.idxs or is_dense(ftypes.get(access.tns))
            for access in expression_accesses(statement.arg)
        )
    )


def identify_full_overwrites(
    bodies: Statements, ftypes: Mapping[Alias, TensorFType]
) -> Statements:
    """The statements of a kernel block, each Einsum annotated with whether
    it overwrites every entry of its tensor."""
    return tuple(
        replace(
            body,
            metadata=(
                *((key, val) for key, val in body.metadata if key != FULL_OVERWRITE),
                (FULL_OVERWRITE, is_full_overwrite(body, ftypes)),
            ),
        )
        if isinstance(body, Einsum) and not body.is_store
        else body
        for body in bodies
    )


class IdentifyFullOverwritesPass(Pass[Function]):
    """Pass that marks the Einsums of each kernel block which write every
    entry of a dense tensor. It reads MASKS, so it runs after
    IdentifyMasksPass."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        ftypes = context.formats
        cfg = context.cfg
        rewritten = cfg.map_blocks(
            lambda block: (
                list(identify_full_overwrites(tuple(block.statements), ftypes))
                if cfg.is_kernel_block(block)
                else block.statements
            )
        )
        program = Function(cfg.name, cfg.args, Body(rewritten.rebuild()))
        context.rebuild_cfg(program)
        return program
