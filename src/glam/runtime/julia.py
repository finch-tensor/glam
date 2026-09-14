"""GLAM's Julia runtime specialization.

Finch owns compilation and the ordinary Julia runtime.  This module owns the
extra lifetime management needed when GLAM repeatedly dispatches captured
kernels from a Python loop.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from threading import local
from typing import Any

import finch.finch_notation.nodes as ntn
from finch.algebra import AbstractFill, Tensor, TensorFType, as_fill, is_dynamic
from finch.compile_jl.compiler import FinchJLKernel
from finch.compile_jl.interop import jl_tensor_to_python, python_tensor_to_jl
from finch.compile_jl.julia import jl
from finch.compile_jl.runtime import FinchJLRuntime
from finch.tensor import BufferizedNDArray, FiberTensor
from finch.tensor.np_wrapper import NumPyWrapper

from .kernel_analyze import reset_positions, return_positions


@dataclass(frozen=True)
class JuliaKernelMetadata:
    """Formal-argument facts GLAM needs to manage reusable outputs."""

    reset_positions: frozenset[int]
    return_positions: tuple[int, ...]


@dataclass(frozen=True)
class BufferID:
    """Stable identifier for a Python tensor's backing buffer."""


@dataclass(frozen=True)
class NumPyBufferID(BufferID):
    """Identify a NumPy-backed buffer by its allocation and view metadata."""

    pointer: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class FiberTensorBufferID(BufferID):
    """Identify a FiberTensor-backed buffer by object identity."""

    object_id: int


@dataclass(frozen=True)
class TensorCacheEntry:
    """A Python tensor and its corresponding Julia tensor wrapper."""

    python_tensor_obj: Any
    julia_buffer_obj: Any


@dataclass
class BufferLease:
    tensor: Tensor
    raw: Any
    key: tuple[str, tuple[int, ...]]
    poolable: bool
    ftype: TensorFType
    shape: tuple[int, ...]
    available: bool = False


class JuliaOwnedTensor(Tensor):
    """A Python tensor handle whose storage remains owned by Julia."""

    def __init__(
        self, raw: Any, lease: BufferLease, runtime: "GlamRuntime"
    ) -> None:
        self.raw = raw
        self.lease = lease
        self._ftype = lease.ftype
        self._shape = lease.shape
        self._runtime = runtime
        self._materialized: Tensor | None = None

    def __del__(self) -> None:
        try:
            self._runtime.release(self)
        except (AttributeError, TypeError):
            pass

    @property
    def __finch_julia_buffer__(self):
        return self.raw

    @property
    def ftype(self) -> TensorFType:
        return self._ftype

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    def _as_tensor(self) -> Tensor:
        if self._materialized is None:
            self._materialized = self._runtime._tensor_to_python(self.raw)
        return self._materialized

    def item(self):
        if not self._shape:
            try:
                return self.raw.lvl.val.to_numpy(copy=False)[0].item()
            except (AttributeError, IndexError, TypeError):
                pass
        return self._as_tensor().item()

    def to_numpy(self):
        return self._as_tensor().to_numpy()

    def to_scipy(self):
        return self._as_tensor().to_scipy()


class GlamRuntime(FinchJLRuntime):
    """Finch Julia runtime with GLAM's direct-dispatch buffer ownership."""

    def __init__(self) -> None:
        self._kernels: dict[Any, FinchJLKernel] = {}
        self._kernels_by_name: dict[str, FinchJLKernel] = {}
        self._tensors: dict[BufferID, TensorCacheEntry] = {}
        self._metadata: dict[str, JuliaKernelMetadata] = {}
        self._state = local()

    def get_cached_kernel(self, key):
        return self._kernels.get(key)

    def cache_kernel(self, key, kernel):
        self._kernels[key] = kernel
        self._kernels_by_name[kernel.func_name] = kernel
        self._metadata[kernel.func_name] = JuliaKernelMetadata(
            reset_positions(kernel.finch_program),
            return_positions(kernel.finch_program),
        )

    def metadata(self, kernel: FinchJLKernel) -> JuliaKernelMetadata:
        return self._metadata[kernel.func_name]

    def _pool(self):
        try:
            return self._state.pool
        except AttributeError:
            self._state.pool = _BufferPool()
            return self._state.pool

    def _tensor_to_jl(self, obj, *, pin_fill: bool = False):
        retained = getattr(obj, "__finch_julia_buffer__", None)
        if retained is not None:
            return retained
        key = self._tensor_cache_key(obj)
        cached = self._tensors.get(key)
        if cached is not None:
            return cached.julia_buffer_obj
        jl_obj = python_tensor_to_jl(obj, pin_fill=pin_fill)
        self._tensors[key] = TensorCacheEntry(obj, jl_obj)
        return jl_obj

    def _tensor_to_python(self, obj):
        result = jl_tensor_to_python(obj)
        if isinstance(result, FiberTensor):
            self._tensors[self._tensor_cache_key(result)] = TensorCacheEntry(result, obj)
        return result

    def kernel_call(self, func_name, args):
        kernel = self._kernels_by_name[func_name]
        finch_fn = getattr(jl, func_name)
        raw_args = [
            self._tensor_to_jl(arg, pin_fill=i in kernel.dynamic_args)
            for i, arg in enumerate(args)
        ]
        results = finch_fn(*raw_args)
        return tuple(self._tensor_to_python(result) for result in results)

    @staticmethod
    def _tensor_cache_key(obj):
        if isinstance(obj, BufferizedNDArray):
            arr = obj.to_numpy()
            pointer = arr.__array_interface__["data"][0]
            return NumPyBufferID(pointer, arr.shape, arr.strides, arr.dtype.str)
        if isinstance(obj, NumPyWrapper):
            arr = obj._data
            pointer = arr.__array_interface__["data"][0]
            return NumPyBufferID(pointer, arr.shape, arr.strides, arr.dtype.str)
        return FiberTensorBufferID(id(obj))

    def close(self) -> None:
        self._kernels.clear()
        self._kernels_by_name.clear()
        self._tensors.clear()
        self._metadata.clear()

    def invoke_direct(
        self,
        kernel: FinchJLKernel,
        variables: tuple[Any, ...],
        bindings: dict[Any, Tensor],
        binding_ftypes: dict[Any, TensorFType],
        binding_idxs: dict[Any, tuple[Any, ...]],
        binding_shapes: dict[Any, int],
        fill_map: dict[Any, AbstractFill] | None,
    ) -> tuple[Tensor, ...]:
        metadata = self.metadata(kernel)
        pool = self._pool()
        preacquired: dict[Any, BufferLease] = {}
        positions = {var: position for position, var in enumerate(variables)}
        for var, ftype in binding_ftypes.items():
            if var in bindings:
                continue
            shape = tuple(binding_shapes.get(idx, 1) for idx in binding_idxs[var])
            fill_value = (
                as_fill(fill_map[var]).as_dynamic()
                if is_dynamic(ftype.fill_value)
                else None
            )
            position = positions[var]
            if position in metadata.reset_positions:
                lease = pool.acquire(
                    self, kernel, ftype, shape, position, fill_value=fill_value
                )
                preacquired[var] = lease
                bindings[var] = lease.tensor
            elif fill_value is not None:
                bindings[var] = ftype.construct(shape, fill_value=fill_value)
            else:
                bindings[var] = ftype.construct(shape)

        leases: list[BufferLease] = []
        raw_args: list[Any] = []
        for position, var in enumerate(variables):
            tensor = bindings[var]
            lease = preacquired.get(var) or pool.input(self, kernel, tensor, position)
            leases.append(lease)
            raw_args.append(lease.raw)

        raw_result = tuple(getattr(jl, kernel.func_name)(*raw_args))
        for position in metadata.reset_positions - set(metadata.return_positions):
            if position < len(leases):
                pool.release_lease(leases[position])
        result: list[Tensor] = []
        for value, position in zip(raw_result, metadata.return_positions, strict=True):
            if position >= len(leases):
                raise RuntimeError("Julia kernel returned an invalid argument position")
            wrapper = JuliaOwnedTensor(value, leases[position], self)
            pool.bind_result(wrapper, leases[position])
            result.append(wrapper)
        return tuple(result)

    def release(self, value: Any) -> None:
        self._pool().release(value)


class _BufferPool:
    def __init__(self) -> None:
        self.free: dict[tuple[str, tuple[int, ...]], list[BufferLease]] = defaultdict(list)
        self.by_value: dict[int, BufferLease] = {}

    @staticmethod
    def _key(
        ftype: TensorFType, shape: tuple[int, ...]
    ) -> tuple[str, tuple[int, ...]]:
        return repr(ftype), shape

    def input(
        self,
        runtime: GlamRuntime,
        kernel: FinchJLKernel,
        tensor: Tensor,
        position: int,
    ) -> BufferLease:
        if isinstance(tensor, JuliaOwnedTensor):
            return tensor.lease
        lease = self.by_value.get(id(tensor))
        if lease is not None:
            return lease
        raw = runtime._tensor_to_jl(tensor, pin_fill=position in kernel.dynamic_args)
        return BufferLease(
            tensor,
            raw,
            ("", ()),
            False,
            tensor.ftype,
            tuple(int(x) for x in tensor.shape),
        )

    def acquire(
        self,
        runtime: GlamRuntime,
        kernel: FinchJLKernel,
        ftype: TensorFType,
        shape: tuple[int, ...],
        position: int,
        *,
        fill_value: AbstractFill | None,
    ) -> BufferLease:
        key = self._key(ftype, shape)
        if self.free[key]:
            lease = self.free[key].pop()
            lease.available = False
            return lease
        tensor = (
            ftype.construct(shape, fill_value=fill_value)
            if fill_value is not None
            else ftype.construct(shape)
        )
        return BufferLease(
            tensor,
            runtime._tensor_to_jl(tensor, pin_fill=position in kernel.dynamic_args),
            key,
            True,
            ftype,
            shape,
        )

    def bind_result(self, value: Tensor, lease: BufferLease) -> None:
        self.by_value[id(value)] = lease

    def release(self, value: Any) -> None:
        lease = self.by_value.pop(id(value), None)
        if lease is not None:
            self.release_lease(lease)

    def release_lease(self, lease: BufferLease) -> None:
        if lease.poolable and not lease.available:
            self.free[lease.key].append(lease)
            lease.available = True
