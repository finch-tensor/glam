"""GLAM's Julia runtime specialization.

Finch owns compilation and the ordinary Julia runtime.  This module owns the
extra lifetime management needed when GLAM repeatedly dispatches captured
kernels from a Python loop.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from threading import local
from typing import Any
import weakref

import finch.finch_notation.nodes as ntn
from finch.algebra import AbstractFill, Tensor, TensorFType, as_fill, is_dynamic
from finch.compile_jl.compiler import FinchJLKernel
from finch.compile_jl.interop import jl_tensor_to_python, python_tensor_to_jl
from finch.compile_jl.julia import jl
from finch.compile_jl.runtime import FinchJLRuntime
from finch.tensor import BufferizedNDArray
from finch.tensor.np_wrapper import NumPyWrapper

from .kernel_analyze import reset_positions, return_positions


@dataclass
class JuliaKernelMetadata:
    """Formal-argument facts GLAM needs to manage reusable outputs."""

    reset_positions: frozenset[int]
    return_positions: tuple[int, ...]
    variables: tuple[Any, ...] = ()
    argument_ftypes: tuple[TensorFType, ...] = ()
    argument_idxs: tuple[tuple[Any, ...], ...] = ()
    program: Any | None = None
    fill_maps: dict[tuple[tuple[Any, AbstractFill], ...], dict[Any, AbstractFill]] = (
        field(default_factory=dict)
    )


@dataclass(frozen=True)
class BufferID:
    """Stable identifier for a Python tensor's backing buffer."""

    pin_fill: bool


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


@dataclass
class BufferLease:
    tensor: Tensor
    raw: Any
    key: tuple[str, tuple[int, ...]]
    poolable: bool
    ftype: TensorFType
    shape: tuple[int, ...]
    pin_fill: bool
    available: bool = False
    owner: "JuliaOwnedTensor | None" = None


class JuliaOwnedTensor(Tensor):
    """A Python tensor handle whose storage remains owned by Julia."""

    def __init__(
        self,
        ftype: TensorFType,
        shape: tuple[int, ...],
        runtime: "GlamRuntime",
        *,
        pin_fill: bool,
        lease: BufferLease | None = None,
    ) -> None:
        self.lease = lease
        self._ftype = ftype
        self._shape = shape
        self._runtime = runtime
        self._pin_fill = pin_fill
        self._reverse_registered = False
        self._materialized: Tensor | None = None

    def __del__(self) -> None:
        try:
            self._runtime.release(self)
        except (AttributeError, RuntimeError, TypeError):
            pass

    @property
    def __finch_julia_buffer__(self):
        return self._runtime._julia_tensor(self)

    @property
    def ftype(self) -> TensorFType:
        return self._ftype

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    def _as_tensor(self) -> Tensor:
        if self._materialized is None:
            self._materialized = jl_tensor_to_python(self.__finch_julia_buffer__)
        return self._materialized

    def item(self):
        if not self._shape:
            try:
                return self.__finch_julia_buffer__.lvl.val.to_numpy(copy=False)[0].item()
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
        self._owned_by_python_buffer: dict[BufferID, JuliaOwnedTensor] = {}
        self._python_buffer_tokens: dict[BufferID, int] = {}
        self._source_finalizers: dict[int, weakref.finalize] = {}
        self._tensors: dict[int, Any] = {}
        self._tensors_by_julia_buffer: weakref.WeakValueDictionary[
            int, JuliaOwnedTensor
        ] = weakref.WeakValueDictionary()
        self._next_buffer_token = 0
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

    def register_call_metadata(
        self,
        kernel: FinchJLKernel,
        binding_ftypes: dict[Any, TensorFType],
        binding_idxs: dict[Any, tuple[Any, ...]],
        program: Any,
    ) -> None:
        """Record the captured-plan facts needed by ``kernel_call``.

        The registration happens once for a prepared kernel.  Thereafter the
        runtime can reconstruct compiler-created formals from ``func_name``
        and the supplied argument tuple alone.
        """

        metadata = self.metadata(kernel)
        if metadata.argument_ftypes:
            return
        metadata.variables = tuple(binding_ftypes)
        metadata.argument_ftypes = tuple(binding_ftypes.values())
        metadata.argument_idxs = tuple(binding_idxs[var] for var in metadata.variables)
        metadata.program = program

    def _pool(self):
        try:
            return self._state.pool
        except AttributeError:
            self._state.pool = _BufferPool()
            return self._state.pool

    def _tensor_to_jl(self, obj, *, pin_fill: bool = False):
        if isinstance(obj, JuliaOwnedTensor):
            return self._julia_tensor(self._owned_variant(obj, pin_fill))
        key = self._tensor_cache_key(obj, pin_fill=pin_fill)
        owned = self._owned_by_python_buffer.get(key)
        if owned is not None:
            if owned._pin_fill != pin_fill:
                raise RuntimeError("Julia buffer requested with a conflicting pin_fill")
            return self._julia_tensor(owned)
        jl_obj = python_tensor_to_jl(obj, pin_fill=pin_fill)
        owned = JuliaOwnedTensor(
            obj.ftype,
            tuple(int(dim) for dim in obj.shape),
            self,
            pin_fill=pin_fill,
        )
        self._register_owned(owned, jl_obj)
        self._owned_by_python_buffer[key] = owned
        self._next_buffer_token += 1
        token = self._next_buffer_token
        self._python_buffer_tokens[key] = token
        self._source_finalizers[token] = weakref.finalize(
            obj, self._drop_python_buffer, key, token
        )
        return jl_obj

    def _tensor_to_python(self, obj):
        owned = self._tensors_by_julia_buffer.get(self._julia_buffer_id(obj))
        if owned is None:
            raise RuntimeError("Julia result has no registered JuliaOwnedTensor")
        return owned

    def _register_owned(
        self, owned: JuliaOwnedTensor, julia_tensor: Any, *, reverse: bool = True
    ) -> None:
        self._tensors[id(owned)] = julia_tensor
        if reverse:
            self._tensors_by_julia_buffer[self._julia_buffer_id(julia_tensor)] = owned
            owned._reverse_registered = True

    def _unregister_owned(self, owned: JuliaOwnedTensor) -> None:
        julia_tensor = self._tensors.pop(id(owned), None)
        if julia_tensor is not None and owned._reverse_registered:
            julia_id = self._julia_buffer_id(julia_tensor)
            if self._tensors_by_julia_buffer.get(julia_id) is owned:
                self._tensors_by_julia_buffer.pop(julia_id, None)
            owned._reverse_registered = False

    def _julia_tensor(self, owned: JuliaOwnedTensor) -> Any:
        try:
            return self._tensors[id(owned)]
        except KeyError as error:
            raise RuntimeError("JuliaOwnedTensor is no longer registered") from error

    def _drop_python_buffer(self, key: BufferID, token: int) -> None:
        if self._python_buffer_tokens.get(key) != token:
            return
        self._python_buffer_tokens.pop(key, None)
        self._source_finalizers.pop(token, None)
        self._owned_by_python_buffer.pop(key, None)

    def _register_pooled_owned(self, lease: BufferLease) -> JuliaOwnedTensor:
        owned = JuliaOwnedTensor(
            lease.ftype,
            lease.shape,
            self,
            pin_fill=lease.pin_fill,
            lease=lease,
        )
        lease.owner = owned
        self._register_owned(owned, lease.raw, reverse=False)
        return owned

    def _owned_variant(
        self, owned: JuliaOwnedTensor, pin_fill: bool
    ) -> JuliaOwnedTensor:
        if owned._pin_fill == pin_fill:
            return owned
        source = owned._as_tensor()
        self._tensor_to_jl(source, pin_fill=pin_fill)
        variant = self._owned_by_python_buffer.get(
            self._tensor_cache_key(source, pin_fill=pin_fill)
        )
        if variant is None:
            raise RuntimeError("Julia buffer variant was not registered")
        return variant

    @staticmethod
    def _julia_buffer_id(obj: Any) -> int:
        return int(jl.objectid(obj))

    def kernel_call(
        self, func_name: str, args: tuple[Tensor | None, ...]
    ) -> tuple[Tensor, ...]:
        """Call a compiled Julia kernel using only its name and arguments."""
        kernel = self._kernels_by_name[func_name]
        metadata = self.metadata(kernel)
        if not metadata.argument_ftypes:
            # Finch's initial eager execution compiles and captures the site
            # before GLAM has access to its prepared binding metadata.
            raw_args = [
                self._tensor_to_jl(arg, pin_fill=i in kernel.dynamic_args)
                for i, arg in enumerate(args)
            ]
            results = getattr(jl, func_name)(*raw_args)
            return tuple(self._tensor_to_python(result) for result in results)
        if len(args) != len(metadata.argument_ftypes):
            raise ValueError("kernel received the wrong number of arguments")

        binding_shapes: dict[Any, int] = {}
        input_fills: list[tuple[Any, AbstractFill]] = []
        for var, idxs, tensor in zip(
            metadata.variables, metadata.argument_idxs, args, strict=True
        ):
            if tensor is None:
                continue
            input_fills.append((var, tensor.ftype.fill_value))
            for idx, dim in zip(idxs, tensor.shape, strict=True):
                if idx is not None:
                    binding_shapes[idx] = dim

        fill_map: dict[Any, AbstractFill] | None = None
        if any(
            is_dynamic(ftype.fill_value) for ftype in metadata.argument_ftypes
        ):
            fill_key = tuple(input_fills)
            fill_map = metadata.fill_maps.get(fill_key)
            if fill_map is None:
                assert metadata.program is not None
                fill_map = metadata.program.infer_fill_value(dict(fill_key))
                metadata.fill_maps[fill_key] = fill_map

        pool = self._pool()
        leases: list[BufferLease] = []
        raw_args: list[Any] = []
        resolved_args = list(args)
        for position, tensor in enumerate(resolved_args):
            ftype = metadata.argument_ftypes[position]
            if tensor is None:
                shape = tuple(
                    binding_shapes.get(idx, 1)
                    for idx in metadata.argument_idxs[position]
                )
                fill_value = (
                    as_fill(fill_map[metadata.variables[position]]).as_dynamic()
                    if is_dynamic(ftype.fill_value)
                    else None
                )
                if position in metadata.reset_positions:
                    lease = pool.acquire(
                        self, kernel, ftype, shape, position, fill_value=fill_value
                    )
                    assert lease.owner is not None
                    tensor = lease.owner
                elif fill_value is not None:
                    tensor = ftype.construct(shape, fill_value=fill_value)
                    lease = pool.input(self, kernel, tensor, position)
                else:
                    tensor = ftype.construct(shape)
                    lease = pool.input(self, kernel, tensor, position)
                resolved_args[position] = tensor
            else:
                lease = pool.input(self, kernel, tensor, position)
            leases.append(lease)
            raw_args.append(lease.raw)

        raw_result = tuple(getattr(jl, func_name)(*raw_args))
        for position in metadata.reset_positions - set(metadata.return_positions):
            if position < len(leases):
                pool.discard(leases[position], self)
        result: list[Tensor] = []
        for _value, position in zip(raw_result, metadata.return_positions, strict=True):
            if position >= len(leases):
                raise RuntimeError("Julia kernel returned an invalid argument position")
            lease = leases[position]
            owned = lease.owner
            if owned is None:
                bound = resolved_args[position]
                assert bound is not None
                owned = (
                    bound
                    if isinstance(bound, JuliaOwnedTensor)
                    else self._owned_by_python_buffer.get(
                        self._tensor_cache_key(bound, pin_fill=lease.pin_fill)
                    )
                )
                if owned is None:
                    raise RuntimeError("Julia result has no registered owner")
            if lease.poolable:
                lease.owner = None
                pool.bind_result(owned, lease)
            result.append(owned)
        return tuple(result)

    @staticmethod
    def _tensor_cache_key(obj, *, pin_fill: bool = False) -> BufferID:
        if isinstance(obj, BufferizedNDArray):
            arr = obj.to_numpy()
            pointer = arr.__array_interface__["data"][0]
            return NumPyBufferID(
                pin_fill, pointer, arr.shape, arr.strides, arr.dtype.str
            )
        if isinstance(obj, NumPyWrapper):
            arr = obj._data
            pointer = arr.__array_interface__["data"][0]
            return NumPyBufferID(
                pin_fill, pointer, arr.shape, arr.strides, arr.dtype.str
            )
        return FiberTensorBufferID(pin_fill, id(obj))

    def close(self) -> None:
        for finalizer in self._source_finalizers.values():
            finalizer.detach()
        self._kernels.clear()
        self._kernels_by_name.clear()
        self._owned_by_python_buffer.clear()
        self._python_buffer_tokens.clear()
        self._source_finalizers.clear()
        self._tensors.clear()
        self._tensors_by_julia_buffer.clear()
        self._metadata.clear()

    def release(self, value: Any) -> None:
        self._pool().release(value)
        if isinstance(value, JuliaOwnedTensor):
            self._unregister_owned(value)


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
            tensor = runtime._owned_variant(
                tensor, position in kernel.dynamic_args
            )
            if tensor.lease is not None:
                return tensor.lease
            return BufferLease(
                tensor,
                runtime._julia_tensor(tensor),
                ("", ()),
                False,
                tensor.ftype,
                tensor.shape,
                tensor._pin_fill,
            )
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
            position in kernel.dynamic_args,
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
            runtime._register_pooled_owned(lease)
            return lease
        tensor = (
            ftype.construct(shape, fill_value=fill_value)
            if fill_value is not None
            else ftype.construct(shape)
        )
        lease = BufferLease(
            tensor,
            python_tensor_to_jl(tensor, pin_fill=position in kernel.dynamic_args),
            key,
            True,
            ftype,
            shape,
            position in kernel.dynamic_args,
        )
        runtime._register_pooled_owned(lease)
        return lease

    def bind_result(self, value: Tensor, lease: BufferLease) -> None:
        self.by_value[id(value)] = lease

    def release(self, value: Any) -> None:
        lease = self.by_value.pop(id(value), None)
        if lease is not None:
            self.release_lease(lease)

    def discard(self, lease: BufferLease, runtime: GlamRuntime) -> None:
        if lease.owner is not None:
            runtime._unregister_owned(lease.owner)
            lease.owner = None
        self.release_lease(lease)

    def release_lease(self, lease: BufferLease) -> None:
        if lease.poolable and not lease.available:
            self.free[lease.key].append(lease)
            lease.available = True
