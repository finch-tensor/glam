"""Find the ftype of each tensor of each kernel block of a Glam IR function,
given its runtime arguments.

The tensors a block defines are given dense formats, whose element types,
dimension types and fills follow from the ftypes of the block's arguments, so
the ftype of each alias is tracked through the blocks in reverse postorder.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from finch.algebra import (
    AbstractFill,
    FType,
    StaticFill,
    TensorFType,
    TupleFType,
    ffuncs,
    ftype,
)
from finch.codegen import NumpyBufferFType
from finch.tensor import BufferizedNDArrayFType, FiberTensorFType

from ...ir.core_nodes import (
    Access,
    Alias,
    Call,
    Einsum,
    Expression,
    Function,
    Literal,
)
from ...ir.glam_op import is_eager_einsum
from ..cfg_builder import CoreCFGBuilder
from ..passes import Pass, GlamPassContext
from ..utils import (
    block_arguments,
    merge_dim_type,
    statement_dims,
    statement_fill,
)
from .fill_analysis import FillAnalysisPass
from .liveness_analysis import LivenessAnalysisPass
from .reduction_init_analysis import ReductionInitAnalysis


def _dense_ftype(
    fill: AbstractFill, shape_type: tuple[FType | None, ...]
) -> TensorFType:
    """The format of a tensor a block defines."""
    fill_ftype = ftype(fill.dtype if isinstance(fill, np.ndarray) else fill)
    dims = tuple(ftype(np.intp) if dim is None else dim for dim in shape_type)
    return BufferizedNDArrayFType(
        buffer_type=NumpyBufferFType(fill_ftype),
        ndim=len(dims),
        dimension_type=TupleFType.from_tuple(dims),
        fill_value=fill,
    )


def block_ftypes(
    bodies: Iterable[Einsum],
    inits: Iterable[Any],
    arguments: Mapping[Alias, TensorFType],
) -> dict[Alias, TensorFType]:
    """The formats of arguments, followed by those of the tensors bodies
    define, given the init of each body as computed by statement_inits. A
    tensor takes the fill of the last Einsum that writes it."""
    fills = {alias: tns.fill_value for alias, tns in arguments.items()}
    shape_types = {alias: tns.shape_type for alias, tns in arguments.items()}
    for body, init in zip(bodies, inits, strict=True):
        fills[body.tns] = statement_fill(body, init, fills)
        if isinstance(body, Einsum):
            shape_types[body.tns] = statement_dims(body, merge_dim_type, shape_types)
    ftypes = dict(arguments)
    for alias in shape_types.keys() - arguments.keys():
        ftypes[alias] = _dense_ftype(fills[alias], shape_types[alias])
    # TODO: hack until formats are inferred. A tensor the block defines and
    # then copies into a fiber tensor takes that tensor's format, so the copy
    # stays sparse.
    for body in bodies:
        match body:
            case Einsum(Literal(op), tns, idxs, Access(src, src_idxs)) if (
                op is ffuncs.overwrite
                and src_idxs == idxs
                and src not in arguments
                and isinstance(ftypes.get(tns), FiberTensorFType)
            ):
                ftypes[src] = ftypes[tns].with_fill(fills[src])
    return ftypes


def eager_ftype(
    op, args: tuple[Expression, ...], ndim: int, ftypes: Mapping[Alias, TensorFType]
) -> TensorFType:
    """The ftype of an eager-only result; eager Finch operations return
    dense BufferizedNDArray tensors."""
    types, fills = [], []
    for arg in args:
        match arg:
            case Literal(value):
                types.append(ftype(value))
                fills.append(StaticFill(value))
            case Access(alias, _):
                types.append(ftypes[alias].element_type)
                fills.append(ftypes[alias].fill_value)
    return BufferizedNDArrayFType(
        buffer_type=NumpyBufferFType(op.element_type(tuple(types))),
        ndim=ndim,
        dimension_type=TupleFType.from_tuple((ftype(np.intp),) * ndim),
        fill_value=op.infer_fill_value_from_args(tuple(fills)),
    )


def _block_arguments(
    bodies: tuple[Einsum, ...],
    produces: tuple[Alias, ...],
    ftypes: Mapping[Alias, TensorFType],
    arg_fills: Mapping[Alias, AbstractFill],
) -> dict[Alias, TensorFType]:
    """The formats of the arguments of a block, with the fills fill analysis
    expects of them."""
    arguments = {alias: ftypes[alias] for alias in block_arguments(bodies, produces)}
    for alias, fill in arg_fills.items():
        known_fill = arguments[alias].fill_value
        if isinstance(fill, StaticFill) and known_fill != fill:
            warnings.warn(
                f"{alias.name} has fill {known_fill!r}, but fill analysis "
                f"expects {fill!r}; compiling with the expected fill",
                stacklevel=2,
            )
        arguments[alias] = arguments[alias].with_fill(fill)
    return arguments


class FTypeAnalysisPass(Pass[Function]):
    """Pass that computes the formats of the arguments and of the defined
    tensors of each kernel block, keyed by the id of the block.
    LivenessAnalysisPass, ReductionInitAnalysis and FillAnalysisPass must run
    first."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        if context.args is None:
            raise ValueError("FTypeAnalysisPass needs runtime arguments")
        live_out = context.get_result(LivenessAnalysisPass)
        block_inits = context.get_result(ReductionInitAnalysis)
        block_arg_fills = context.get_result(FillAnalysisPass).block_arg_fills
        ftypes: dict[Alias, TensorFType] = {
            alias: tensor.ftype
            for alias, tensor in zip(program.args, context.args, strict=True)
        }
        result: dict[str, dict[Alias, TensorFType]] = {}
        # Blocks are visited in reverse postorder, so an alias is typed before
        # the blocks which read it.
        for block in context.cfg.reverse_postorder():
            if CoreCFGBuilder.is_kernel_block(block):
                bodies = tuple(block.statements)
                produces = tuple(
                    sorted(live_out[block.id], key=lambda alias: alias.name)
                )
                arguments = _block_arguments(
                    bodies, produces, ftypes, block_arg_fills.get(block.id, {})
                )
                result[block.id] = block_ftypes(
                    bodies, block_inits[block.id], arguments
                )
                # TODO: we really should be doing dataflow analysis for ftypes,
                # what we are doing with our current approach assumes that
                # ftypes from multiple branches for the same alias are the same
                # which may not be true.
                ftypes.update({alias: result[block.id][alias] for alias in produces})
            for statement in block.statements:
                match statement:
                    case Einsum(_, alias, idxs, Call(Literal(op), args)) if (
                        is_eager_einsum(statement)
                    ):
                        ftypes[alias] = eager_ftype(op, args, len(idxs), ftypes)
        context.set_result(self, result)
        return program
