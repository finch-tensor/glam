from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

import finch
import numpy as np
from finch.algebra import AbstractFill, StaticFill, TupleFType, ftype, is_dynamic
from finch.codegen import NumpyBufferFType
from finch.compile_jl.interop import _as_julia_scalar, tensor_to_jl
from finch.compile_jl.julia import jl
from finch.compile_jl.runtime import DefaultFinchJLRuntime, JuliaOwnedTensor
from finch.tensor import BufferizedNDArrayFType

from . import core_nodes as glm


class EagerGlamOp(ABC):
    def __str__(self) -> str:
        return type(self).__name__.removesuffix("Op").lower()

    @abstractmethod
    def element_type(self, arg_types: tuple[Any, ...]):
        pass

    @abstractmethod
    def infer_fill_value_from_args(
        self, arg_fills: tuple[AbstractFill, ...]
    ) -> AbstractFill:
        """Infer this operation's tensor fill from its operand fills."""
        pass

    @abstractmethod
    def evaluate(
        self,
        args: tuple[Any, ...],
        expected_fill: AbstractFill,
        runtime: DefaultFinchJLRuntime,
    ) -> JuliaOwnedTensor:
        """Compute this operation's result in Julia, giving it the fill that
        fill analysis expects the result to have."""
        pass


class _ArangeOp(EagerGlamOp):
    def evaluate(
        self,
        args: tuple[Any, ...],
        expected_fill: AbstractFill,
        runtime: DefaultFinchJLRuntime,
    ) -> JuliaOwnedTensor:
        tensor = finch.asarray(np.arange(*args, dtype=np.int64)).with_fill(
            expected_fill
        )
        pin_fill = is_dynamic(expected_fill)
        raw = tensor_to_jl(tensor, pin_fill=pin_fill)
        return JuliaOwnedTensor(
            tensor.ftype, tuple(tensor.shape), runtime.release, raw, pin_fill
        )

    def element_type(self, arg_types: tuple[Any, ...]):
        return ftype(np.int64)

    def infer_fill_value_from_args(
        self, arg_fills: tuple[AbstractFill, ...]
    ) -> AbstractFill:
        # arange is dense and therefore has no meaningful sparse background.
        # Use the max integer sentinel
        return StaticFill(np.iinfo(np.int64).max)


class _FullOp(EagerGlamOp):
    def evaluate(
        self,
        args: tuple[Any, ...],
        expected_fill: AbstractFill,
        runtime: DefaultFinchJLRuntime,
    ) -> JuliaOwnedTensor:
        shape, value = args
        shape = tuple(int(dim) for dim in np.atleast_1d(shape))
        value = np.asarray(value)[()]
        pin_fill = is_dynamic(expected_fill)
        fill = value.dtype.type(0 if pin_fill else expected_fill.value)
        lvl = jl.ElementLevel(
            _as_julia_scalar(fill),
            jl.fill(_as_julia_scalar(value), int(np.prod(shape))),
        )
        for dim in reversed(shape):
            lvl = jl.DenseLevel(lvl, dim)
        tensor_ftype = BufferizedNDArrayFType(
            buffer_type=NumpyBufferFType(ftype(value.dtype.type)),
            ndim=len(shape),
            dimension_type=TupleFType.from_tuple((ftype(np.intp),) * len(shape)),
            fill_value=expected_fill,
        )
        return JuliaOwnedTensor(
            tensor_ftype, shape, runtime.release, jl.Tensor(lvl), pin_fill
        )

    def element_type(self, arg_types: tuple[Any, ...]):
        return arg_types[1]

    def infer_fill_value_from_args(
        self, arg_fills: tuple[AbstractFill, ...]
    ) -> AbstractFill:
        return arg_fills[1]


arange = _ArangeOp()
full = _FullOp()


def is_eager_einsum(node: glm.Node) -> bool:
    """Whether node is an Einsum that evaluates an eager operation."""
    return (
        isinstance(node, glm.Einsum)
        and isinstance(node.arg, glm.Call)
        and isinstance(node.arg.op.val, EagerGlamOp)
    )
