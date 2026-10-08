"""Compile the EinsumBlocks of a Glam IR program to Finch Julia kernels."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from finch.algebra import (
    AbstractFill,
    StaticFill,
    Tensor,
    TensorFType,
    TupleFType,
    ftype,
)
from finch.codegen import NumpyBufferFType
from finch.compile_jl import FinchJLCompiler
from finch.tensor import BufferizedNDArrayFType

from ..backend.runtime import JL_RUNTIME
from ..ir.glam_nodes import (
    Access,
    Alias,
    Body,
    Call,
    Einsum,
    EinsumBlock,
    Expression,
    Function,
    IfElse,
    Literal,
    Node,
    While,
)
from ..ir.einsum_properties import block_arguments
from .kernels import BlockKernels, CompiledBlock
from .notation_lowerer import NotationLowerer


class JLLowerer:
    """Lower each EinsumBlock of a Glam IR function to Finch Notation and
    compile it to a Finch Julia kernel."""

    def __init__(self):
        self.compiler = FinchJLCompiler(JL_RUNTIME)
        # The ftype of each alias defined so far. Statements are visited in
        # program order, so an alias is defined before the blocks that read it.
        self.tensor_ftypes: dict[Alias, TensorFType] = {}
        self.block_arg_fills: dict[int, dict[Alias, AbstractFill]] = {}
        self.block_inits: dict[int, tuple[Any, ...]] = {}
        self.kernels: BlockKernels = {}

    def compile_block(
        self,
        block: EinsumBlock,
        arguments: dict[Alias, TensorFType],
        inits: tuple[Any, ...],
    ) -> tuple[CompiledBlock, dict[Alias, TensorFType]]:
        """Compile block for the ftypes of the aliases it reads before
        defining, and the inits of its Einsums.

        Returns the compiled block and the ftypes of the aliases it produces.
        """
        lowered = NotationLowerer()(block, arguments, inits)
        lib = self.compiler(lowered.module)
        compiled = CompiledBlock(
            lib.main, lowered.arguments, lowered.produced, lowered.shape_vars
        )
        return compiled, lowered.produced_ftypes

    def _block_arguments(self, block: EinsumBlock) -> dict[Alias, TensorFType]:
        arguments = {alias: self.tensor_ftypes[alias] for alias in block_arguments(block)}
        for alias, fill in self.block_arg_fills.get(id(block), {}).items():
            known_fill = arguments[alias].fill_value
            if isinstance(fill, StaticFill) and known_fill != fill:
                warnings.warn(
                    f"{alias.name} has fill {known_fill!r}, but fill analysis "
                    f"expects {fill!r}; compiling with the expected fill",
                    stacklevel=2,
                )
            arguments[alias] = arguments[alias].with_fill(fill)
        return arguments

    def _visit(self, node: Node) -> None:
        match node:
            case EinsumBlock():
                compiled, produced_ftypes = self.compile_block(
                    node, self._block_arguments(node), self.block_inits[id(node)]
                )
                self.kernels[id(node)] = compiled
                # TODO: we really should be doing dataflow analysis for ftypes,
                # what we are doing with our current approach assumes that
                # ftypes from multiple branches for the same alias are the same
                # which may not be true.
                self.tensor_ftypes.update(produced_ftypes)
            case Einsum(_, alias, idxs, Call(Literal(op), args)):
                # Einsums outside blocks are eager.
                self.tensor_ftypes[alias] = self._eager_ftype(op, args, len(idxs))
            case Function(_, _, body):
                self._visit(body)
            case Body(bodies) | While(_, bodies):
                for body in bodies:
                    self._visit(body)
            case IfElse(_, if_bodies, else_bodies):
                for body in (*if_bodies, *else_bodies):
                    self._visit(body)

    def _eager_ftype(self, op, args: tuple[Expression, ...], ndim: int) -> TensorFType:
        """The ftype of an eager-only result; eager Finch operations return
        dense BufferizedNDArray tensors."""
        types, fills = [], []
        for arg in args:
            match arg:
                case Literal(value):
                    types.append(ftype(value))
                    fills.append(StaticFill(value))
                case Access(alias, _):
                    types.append(self.tensor_ftypes[alias].element_type)
                    fills.append(self.tensor_ftypes[alias].fill_value)
        return BufferizedNDArrayFType(
            buffer_type=NumpyBufferFType(op.element_type(tuple(types))),
            ndim=ndim,
            dimension_type=TupleFType.from_tuple((ftype(np.intp),) * ndim),
            fill_value=op.infer_fill_value_from_args(tuple(fills)),
        )

    def __call__(
        self,
        program: Function,
        args: tuple[Tensor, ...],
        block_arg_fills: dict[int, dict[Alias, AbstractFill]],
        block_inits: dict[int, tuple[Any, ...]],
    ) -> BlockKernels:
        """Compile the EinsumBlocks to FinchJLKernels

        program: program whose blocks to compile
        args: runtime input tensors
        block_arg_fills: result of FillAnalysisPass, mapping the id of each
                         block to the fills of its arguments
        block_inits: result of ElementTypeAnalysisPass, mapping the id of
                     each block to the inits of its Einsums

        Returns a CompiledBlock for each block, keyed by id(block).
        """
        self.tensor_ftypes = {
            alias: arg.ftype for alias, arg in zip(program.args, args, strict=True)
        }
        self.block_arg_fills = block_arg_fills
        self.block_inits = block_inits
        self.kernels = {}
        self._visit(program)
        return self.kernels
