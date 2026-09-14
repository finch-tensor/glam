"""Direct dispatch to Julia kernels captured during a lazy warm-up.

The initial execution of a compute site still constructs and executes Finch's
lazy plan: this is how Finch schedules and compiles the Julia kernel.  After
that one warm-up, Glam binds the kernel's inputs to live Python tensors and
calls ``mod.main`` directly.  In particular, the fast path never traverses an
``EffectBlob`` or reconstructs a Finch plan.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import inspect
from functools import wraps
from threading import local
from typing import Any

from finch.algebra import AbstractFill, as_fill, is_dynamic
from finch.algebra.tensor import Tensor, TensorFType
from finch.autoschedule import get_default_scheduler
from finch.autoschedule.executor import LogicExecutor, extract_tensors
from finch.autoschedule.normalize import LogicNormalizer, normalize_names
from finch.finch_logic import Alias, Field, Literal, Plan, Produces, Query, Table
from finch.interface.fuse import compute as finch_compute
from finch.interface import lazy as finch_lazy
from finch.interface.lazy import LazyTensor, asarray
from finch.symbolic import gensym


_MISSING = object()
_state = local()


def _kernel_sites() -> dict[str, "KernelSite"]:
    try:
        return _state.kernel_sites
    except AttributeError:
        _state.kernel_sites = {}
        return _state.kernel_sites


def _invocation_epochs() -> dict[str, int]:
    try:
        return _state.invocation_epochs
    except AttributeError:
        _state.invocation_epochs = {}
        return _state.invocation_epochs


def _next_epoch() -> int:
    epoch = getattr(_state, "next_epoch", 0) + 1
    _state.next_epoch = epoch
    return epoch


@dataclass
class BufferLease:
    """One GLAM-owned Julia buffer and its Python-facing tensor wrapper."""

    tensor: Tensor
    raw: Any
    key: tuple[str, tuple[int, ...]]
    poolable: bool
    ftype: TensorFType
    shape: tuple[int, ...]
    wrapper: Tensor | None = None
    available: bool = False


class JuliaOwnedTensor(Tensor):
    """A Python tensor handle whose storage remains owned by Julia.

    Direct Julia kernels exchange opaque ``Finch.Tensor`` values.  Decoding a
    returned value into a ``FiberTensor`` only to encode it again at the next
    direct call walks its complete level hierarchy twice.  This handle keeps
    the returned Julia object live and materializes a regular Finch tensor
    only when code leaves the direct-dispatch path (for example, ``to_numpy``).
    """

    def __init__(
        self, raw: Any, lease: BufferLease, kernel: Any, pool: "JuliaBufferPool"
    ) -> None:
        self.raw = raw
        self.lease = lease
        # These values are invariant for a pool lease. Reading ``ftype`` from
        # BufferizedNDArray rebuilds a full FType object, so reuse the metadata
        # captured at lease creation for every Julia-owned result wrapper.
        self._ftype = lease.ftype
        self._shape = lease.shape
        self._kernel = kernel
        self._pool = pool
        self._materialized: Tensor | None = None

    def __del__(self) -> None:
        # Loop-carried results commonly replace the preceding value at the
        # next iteration. Reclaim that old output when its final Python alias
        # disappears, so the pool can alternate buffers instead of allocating
        # one new reset-safe result per iteration.
        try:
            self._pool.release(self)
        except (AttributeError, TypeError):
            # Interpreter shutdown may have already cleared module globals.
            pass

    @property
    def __finch_julia_buffer__(self):
        """Interop protocol for passing this Julia-owned value through Finch."""

        return self.raw

    @property
    def ftype(self) -> TensorFType:
        return self._ftype

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    def _as_tensor(self) -> Tensor:
        if self._materialized is None:
            value = self._kernel.from_julia_buffer(self.raw)
            if not isinstance(value, Tensor):
                raise TypeError("Julia tensor buffer did not produce a Finch tensor")
            self._materialized = value
        return self._materialized

    def item(self):
        # Loop predicates are scalar Julia tensors.  Reading their sole Julia
        # buffer entry avoids reconstructing an ElementLevel/FiberTensor just
        # to branch in the Python orchestrator.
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


class JuliaBufferPool:
    """Thread-local pool owned by GLAM, not by individual Finch kernels."""

    def __init__(self) -> None:
        self.free: dict[tuple[str, tuple[int, ...]], list[BufferLease]] = defaultdict(list)
        self.by_value: dict[int, BufferLease] = {}
        self.by_raw: dict[int, BufferLease] = {}

    @staticmethod
    def prototype(
        ftype: TensorFType, shape: tuple[int, ...]
    ) -> tuple[str, tuple[int, ...]]:
        """Return a pool key without materializing a Python tensor."""

        return repr(ftype), shape

    def input(self, kernel: Any, tensor: Tensor, position: int) -> BufferLease:
        if isinstance(tensor, JuliaOwnedTensor):
            # The previous direct kernel already returned the Julia buffer
            # needed by this call.  Do not decode and re-encode it.
            return tensor.lease
        lease = self.by_value.get(id(tensor))
        if lease is not None:
            return lease
        raw = kernel.to_julia_buffer(tensor, position)
        lease = self.by_raw.get(kernel.buffer_identity(raw))
        if lease is not None:
            self.by_value[id(tensor)] = lease
            return lease
        # Non-poolable caller values never need a compatibility key. Avoid a
        # Julia type/shape query on every loop-carried input.
        lease = BufferLease(
            tensor,
            raw,
            ("", ()),
            False,
            tensor.ftype,
            tuple(int(dim) for dim in tensor.shape),
        )
        self.by_raw[kernel.buffer_identity(raw)] = lease
        return lease

    def acquire(
        self,
        kernel: Any,
        ftype: TensorFType,
        shape: tuple[int, ...],
        position: int,
        *,
        fill_value: AbstractFill | None = None,
    ) -> BufferLease:
        """Lease reset-safe scratch storage, constructing it only when cold."""

        key = self.prototype(ftype, shape)
        if self.free[key]:
            lease = self.free[key].pop()
            lease.available = False
            return lease
        tensor = (
            ftype.construct(shape, fill_value=fill_value)
            if fill_value is not None
            else ftype.construct(shape)
        )
        raw = kernel.to_julia_buffer(tensor, position)
        lease = BufferLease(tensor, raw, key, True, ftype, shape)
        self.by_raw[kernel.buffer_identity(raw)] = lease
        return lease

    def bind_result(self, value: Tensor, lease: BufferLease) -> None:
        self.by_value[id(value)] = lease

    def lease_for_raw(self, kernel: Any, raw: Any) -> BufferLease | None:
        return self.by_raw.get(kernel.buffer_identity(raw))

    def release(self, value: Any) -> None:
        lease = self.by_value.pop(id(value), None)
        if lease is not None:
            self.release_lease(lease)

    def release_lease(self, lease: BufferLease) -> None:
        """Return an unreturned reset scratch lease to its exact pool."""
        if lease.poolable and not lease.available:
            self.free[lease.key].append(lease)
            lease.available = True


def _buffer_pool() -> JuliaBufferPool:
    try:
        return _state.buffer_pool
    except AttributeError:
        _state.buffer_pool = JuliaBufferPool()
        return _state.buffer_pool


def _split_args(arg):
    args = arg if isinstance(arg, tuple) else (arg,)
    outputs = [None for _ in args]
    lazy_args: list[LazyTensor] = []
    lazy_arg_idxs: list[int] = []
    for i, arg_i in enumerate(args):
        if isinstance(arg_i, LazyTensor):
            lazy_args.append(arg_i)
            lazy_arg_idxs.append(i)
        else:
            outputs[i] = arg_i
    return args, outputs, lazy_args, lazy_arg_idxs


def _finish(arg, outputs, lazy_args, lazy_arg_idxs, result):
    for lazy_idx, out_idx in enumerate(lazy_arg_idxs):
        device = lazy_args[lazy_idx].device
        value = result[lazy_idx]
        outputs[out_idx] = (
            asarray(value.item(), device=device)
            if len(value.shape) == 0
            else asarray(value, device=device)
        )
    return tuple(outputs) if isinstance(arg, tuple) else outputs[0]


def _make_plan(lazy_args: list[LazyTensor]) -> Plan:
    """Build the one-off plan used for a site's lazy warm-up."""

    vars = tuple(Alias(gensym("A")) for _ in lazy_args)
    root_ctx = lazy_args[0].ctx.join(*[x.ctx for x in lazy_args[1:]])
    bodies = tuple(
        Query(
            var,
            Table(
                arg.data,
                tuple(Field(gensym("i")) for _ in range(len(arg.shape))),
            ),
        )
        for arg, var in zip(lazy_args, vars, strict=True)
    )
    return Plan(root_ctx.trace() + bodies + (Produces(vars),))


@dataclass
class PreparedKernel:
    """A Finch cached-kernel entry and the tensors bound during warm-up."""

    entry: tuple[
        Any,
        dict[Alias, TensorFType],
        dict[Alias, tuple[Field | None, ...]],
        Plan,
    ]
    input_tensors: tuple[Tensor, ...]
    input_slots: tuple[int, ...]
    input_ftypes: tuple[TensorFType, ...]

    def run_inputs(self, inputs: tuple[Tensor, ...], *, check_ftypes: bool = True):
        if check_ftypes and tuple(tns.ftype for tns in inputs) != self.input_ftypes:
            return _MISSING

        mod, binding_ftypes, binding_idxs, final_prgm = self.entry
        variables = tuple(binding_ftypes)
        bindings = {
            variables[slot]: tensor
            for slot, tensor in zip(self.input_slots, inputs, strict=True)
        }
        provided_vars = set(bindings)
        binding_shapes: dict[Field | None, int] = {}
        for var, tns in bindings.items():
            for idx, dim in zip(binding_idxs[var], tns.shape, strict=True):
                if idx is not None:
                    binding_shapes[idx] = dim

        fill_map: dict[Alias, AbstractFill] | None = None
        if any(
            is_dynamic(tns_ftype.fill_value)
            for var, tns_ftype in binding_ftypes.items()
            if var not in bindings
        ):
            fill_map = final_prgm.infer_fill_value(
                {var: tns.ftype.fill_value for var, tns in bindings.items()}
            )

        kernel = mod.main
        # Keep reset-safe temporaries out of ``bindings`` until the pool has
        # determined whether it already owns a compatible buffer.  Previously
        # every invocation constructed these tensors before ``acquire`` could
        # return a reusable Julia buffer.
        pool = _buffer_pool()
        has_julia_buffer_bridge = all(
            hasattr(kernel, attr)
            for attr in (
                "metadata",
                "to_julia_buffer",
                "from_julia_buffer",
                "invoke_julia_buffers",
            )
        )
        reset_positions = (
            kernel.metadata.reset_positions if has_julia_buffer_bridge else frozenset()
        )
        preacquired: dict[Alias, BufferLease] = {}
        variable_positions = {var: position for position, var in enumerate(variables)}
        for var, tns_ftype in binding_ftypes.items():
            if var in bindings:
                continue
            shape = tuple(binding_shapes.get(idx, 1) for idx in binding_idxs[var])
            fill_value: AbstractFill | None = None
            if is_dynamic(tns_ftype.fill_value):
                assert fill_map is not None
                fill_value = as_fill(fill_map[var]).as_dynamic()

            position = variable_positions[var]
            if position in reset_positions:
                lease = pool.acquire(
                    kernel,
                    tns_ftype,
                    shape,
                    position,
                    fill_value=fill_value,
                )
                preacquired[var] = lease
                # The binding is retained for the existing shape and fill
                # inference machinery; its Julia buffer is used directly.
                bindings[var] = lease.tensor
            elif fill_value is not None:
                bindings[var] = tns_ftype.construct(shape, fill_value=fill_value)
            else:
                bindings[var] = tns_ftype.construct(shape)

        # The Julia bridge is optional so other Finch backends retain their
        # ordinary call semantics.
        if not has_julia_buffer_bridge:
            return tuple(kernel(*bindings.values()))

        raw_args: list[Any] = []
        leases: list[BufferLease] = []
        for position, var in enumerate(variables):
            tensor = bindings[var]
            if var in preacquired:
                lease = preacquired[var]
            elif var not in provided_vars:
                # This is a compiler-created writable argument. Only a Finch
                # proof that it resets before read permits pooled reuse.
                lease = pool.input(kernel, tensor, position)
            else:
                lease = pool.input(kernel, tensor, position)
            raw_args.append(lease.raw)
            leases.append(lease)

        raw_result = kernel.invoke_julia_buffers(raw_args)
        returned_positions = set(kernel.metadata.return_positions)
        for position in kernel.metadata.reset_positions - returned_positions:
            if position < len(leases):
                pool.release_lease(leases[position])
        # ``return_positions`` is computed from the Finch kernel's formal
        # return arguments, so each result corresponds to this exact input
        # lease.  Preserve the returned Julia buffer rather than decoding a
        # FiberTensor that the next direct kernel would immediately re-encode.
        result_values: list[Any] = []
        for value, position in zip(
            raw_result, kernel.metadata.return_positions, strict=True
        ):
            if position >= len(leases):
                raise RuntimeError("Julia kernel returned an invalid argument position")
            lease = leases[position]
            wrapper = JuliaOwnedTensor(value, lease, kernel, pool)
            result_values.append(wrapper)
        result = tuple(result_values)
        for value, position in zip(result, kernel.metadata.return_positions, strict=True):
            if position < len(leases) and isinstance(value, Tensor):
                pool.bind_result(value, leases[position])
        return result


def _prepared_kernel(
    prgm: Plan, ctx: Any, entry: Any | None = None
) -> PreparedKernel | None:
    """Recover Finch's just-compiled entry without inspecting an EffectBlob."""

    if not isinstance(ctx, LogicNormalizer) or not isinstance(ctx.ctx, LogicExecutor):
        return None
    executor = ctx.ctx
    if not executor.cache:
        return None

    stmt, bindings = normalize_names(prgm, {})
    stmt, bindings = extract_tensors(stmt, bindings)
    binding_ftypes = {var: val.ftype for var, val in bindings.items()}
    entry = entry or executor.cached_kernels.get((stmt, tuple(binding_ftypes.items())))
    if entry is None:
        return None
    entry_ftypes = tuple(entry[1].values())
    available = list(bindings.values())
    input_slots: list[int] = []
    inputs: list[Tensor] = []
    for slot, expected in enumerate(entry_ftypes):
        match = next(
            (i for i, tensor in enumerate(available) if tensor.ftype == expected),
            None,
        )
        if match is None:
            continue
        inputs.append(available.pop(match))
        input_slots.append(slot)
    return PreparedKernel(
        entry,
        tuple(inputs),
        tuple(input_slots),
        tuple(tns.ftype for tns in inputs),
    )


@dataclass
class KernelSite:
    """One dynamically specialized call to a Finch Julia kernel."""

    prepared: PreparedKernel
    # A source is a live-value position or a warm-up-only plan constant.
    input_sources: tuple[int | Tensor, ...]
    lazy_positions: tuple[int, ...]
    devices: tuple[Any, ...]
    validated_epoch: int | None = None

    def run(self, candidates: tuple[Any, ...], current_outputs: tuple[Any, ...]):
        try:
            inputs = tuple(
                candidates[source] if isinstance(source, int) else source
                for source in self.input_sources
            )
        except IndexError:
            return _MISSING
        if not all(isinstance(value, Tensor) for value in inputs):
            return _MISSING
        result = self.prepared.run_inputs(inputs, check_ftypes=False)
        if result is _MISSING or len(result) != len(self.lazy_positions):
            return _MISSING
        outputs = list(current_outputs)
        for position, value, device in zip(
            self.lazy_positions, result, self.devices, strict=True
        ):
            outputs[position] = (
                asarray(value.item(), device=device)
                if len(value.shape) == 0
                # The direct branch already has a Finch tensor handle (often
                # a JuliaOwnedTensor). Rewrapping it as a lazy array only
                # recreates Python wrappers before the next Julia call.
                else value
            )
        # Every current output is overwritten by this compute boundary. Its
        # old lease is now dead unless the Julia call returned that same lease.
        # Other source aliases keep their own mappings, so aliases such as
        # ``previous = D`` are retained until they are themselves replaced.
        for value in current_outputs:
            _buffer_pool().release(value)
        return tuple(outputs)


def begin_kernel_invocation(site_ids: tuple[str, ...]) -> None:
    """Start an invocation epoch for every direct site in a Glam function."""

    epochs = _invocation_epochs()
    for site_id in site_ids:
        epochs[site_id] = _next_epoch()


def kernel_site_ready(site_id: str, candidates: tuple[Any, ...] | None = None) -> bool:
    """Whether a compatible direct Julia call is available at this site."""

    site = _kernel_sites().get(site_id)
    if site is None:
        return False
    epoch = _invocation_epochs().get(site_id)
    if epoch is not None and site.validated_epoch == epoch:
        return True
    if candidates is None:
        return True
    try:
        inputs = tuple(
            candidates[source] if isinstance(source, int) else source
            for source in site.input_sources
        )
    except IndexError:
        return False
    compatible = all(
        isinstance(value, Tensor)
        and (
            isinstance(value, JuliaOwnedTensor) or value.ftype == expected_ftype
        )
        for value, expected_ftype in zip(
            inputs, site.prepared.input_ftypes, strict=True
        )
    )
    if compatible and epoch is not None:
        site.validated_epoch = epoch
    return compatible


def materialize(arg, site_id: str | None = None):
    """Preserve ordinary Finch materialization outside outlined loop regions."""

    # ``site_id`` is retained in generated code so the outlining pass can
    # recognize a compute site.  Ordinary materialization does not cache it.
    del site_id
    return finch_compute(arg)


def _tensor_candidates(value: Any) -> tuple[Tensor, ...]:
    """Flatten Tensor leaves for a direct eager Array-API call site."""

    if isinstance(value, Tensor):
        return (value,)
    if isinstance(value, tuple | list):
        return tuple(item for child in value for item in _tensor_candidates(child))
    if isinstance(value, dict):
        return tuple(item for child in value.values() for item in _tensor_candidates(child))
    return ()


def _contains_lazy(value: Any) -> bool:
    if isinstance(value, LazyTensor):
        return True
    if isinstance(value, tuple | list):
        return any(_contains_lazy(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_lazy(item) for item in value.values())
    return False


class DirectArrayNamespace:
    """Materialize eager Array-API calls through the direct-kernel cache."""

    def __init__(self, namespace: Any, cache_namespace: str) -> None:
        self._namespace = namespace
        self._cache_namespace = cache_namespace

    def __getattr__(self, name: str):
        eager_fn = getattr(self._namespace, name)
        lazy_fn = getattr(finch_lazy, name, None)
        if not callable(eager_fn) or not callable(lazy_fn):
            return eager_fn

        @wraps(eager_fn)
        def direct_eager(*args, **kwargs):
            if _contains_lazy(args) or _contains_lazy(kwargs):
                return eager_fn(*args, **kwargs)
            lazy_result = lazy_fn(*args, **kwargs)
            if not isinstance(lazy_result, LazyTensor):
                return lazy_result
            caller = inspect.currentframe().f_back
            assert caller is not None
            site_id = (
                f"{self._cache_namespace}:{caller.f_code.co_name}:"
                f"{caller.f_lasti}:{name}"
            )
            candidates = _tensor_candidates((args, kwargs))
            if kernel_site_ready(site_id, candidates):
                return run_compiled_kernel(candidates, (lazy_result,), site_id)[0]
            return capture_compiled_kernel(lazy_result, candidates, site_id)

        return direct_eager


def direct_array_namespace(namespace: Any, cache_namespace: str) -> DirectArrayNamespace:
    """Wrap a Finch Array-API namespace with direct eager dispatch sites."""

    return DirectArrayNamespace(namespace, cache_namespace)


def capture_compiled_kernel(
    arg: tuple[Any, ...], candidates: tuple[Any, ...], site_id: str
):
    """Warm up a lazy site once, then bind its kernel to live Python values."""

    _, outputs, lazy_args, lazy_arg_idxs = _split_args(arg)
    if not lazy_args:
        return materialize(arg)

    prgm = _make_plan(lazy_args)
    ctx = get_default_scheduler()
    before: set[Any] | None = None
    if isinstance(ctx, LogicNormalizer) and isinstance(ctx.ctx, LogicExecutor):
        before = set(ctx.ctx.cached_kernels)
    result = ctx(prgm)
    fresh_entry = None
    if before is not None:
        new_keys = [key for key in ctx.ctx.cached_kernels if key not in before]
        if len(new_keys) == 1:
            fresh_entry = ctx.ctx.cached_kernels[new_keys[0]]
    prepared = _prepared_kernel(prgm, ctx, fresh_entry)
    if prepared is None:
        return _finish(arg, outputs, lazy_args, lazy_arg_idxs, result)

    candidate_by_id = {
        id(value): index
        for index, value in enumerate(candidates)
        if isinstance(value, Tensor)
    }
    sources = tuple(
        candidate_by_id.get(id(value), value) for value in prepared.input_tensors
    )
    _kernel_sites()[site_id] = KernelSite(
        prepared=prepared,
        input_sources=sources,
        lazy_positions=tuple(lazy_arg_idxs),
        devices=tuple(value.device for value in lazy_args),
    )
    return _finish(arg, outputs, lazy_args, lazy_arg_idxs, result)


def run_compiled_kernel(
    candidates: tuple[Any, ...], current_outputs: tuple[Any, ...], site_id: str
):
    """Invoke a captured Julia kernel without constructing a lazy graph."""

    site = _kernel_sites().get(site_id)
    if site is None:
        raise RuntimeError(f"Julia kernel site {site_id!r} has not been captured")
    result = site.run(candidates, current_outputs)
    if result is _MISSING:
        _kernel_sites().pop(site_id, None)
        raise RuntimeError("stale Glam Julia kernel specialization")
    return result
