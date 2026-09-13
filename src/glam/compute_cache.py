"""A per-Glam-site fast path for repeatedly materializing the same lazy plan.

Finch's normal kernel cache lives below plan construction, alpha-normalization,
and tensor extraction.  A loop in a compiled Glam function therefore pays for
those steps even when its Julia kernel is already cached.  This module keeps a
prepared executor entry for one *syntactic* ``compute`` site and, after its
first execution, binds the current tensors directly to that entry.

The cache is deliberately conservative: if the effect-blob topology or the
input FTypes change, it falls back to Finch's ordinary ``compute`` path and
refreshes the site template.  It is an execution-template cache, not a
replacement for Finch's general kernel cache.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from functools import wraps
from threading import local
from typing import Any

from finch.algebra import AbstractFill, as_fill, is_dynamic
from finch.algebra.tensor import Tensor, TensorFType
from finch.autoschedule import get_default_scheduler
from finch.autoschedule.executor import LogicExecutor, extract_tensors
from finch.autoschedule.normalize import LogicNormalizer, normalize_names
from finch.finch_logic import Alias, Field, Literal, Plan, Produces, Query, Table
from finch.interface import lazy as finch_lazy
from finch.interface.fuse import compute as finch_compute
from finch.interface.lazy import EffectBlob, LazyTensor, asarray
from finch.symbolic import TermTree, gensym


_MISSING = object()
_site_state = local()


def _sites() -> dict[str, "PreparedCompute"]:
    try:
        return _site_state.sites
    except AttributeError:
        _site_state.sites = {}
        return _site_state.sites


def clear_compute_site_cache() -> None:
    """Clear execution templates for the calling thread.

    This is primarily useful to benchmarks and tests.  Finch's own kernel
    cache remains intact.
    """

    _sites().clear()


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


def _make_plan(lazy_args: list[LazyTensor]):
    """Mirror Finch's plan construction, retaining the root effect blob."""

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
    return Plan(root_ctx.trace() + bodies + (Produces(vars),)), root_ctx


def _finish(arg, outputs, lazy_args, lazy_arg_idxs, result):
    for lazy_idx, out_idx in enumerate(lazy_arg_idxs):
        device = lazy_args[lazy_idx].device
        if len(result[lazy_idx].shape) == 0:
            outputs[out_idx] = asarray(result[lazy_idx].item(), device=device)
        else:
            outputs[out_idx] = asarray(result[lazy_idx], device=device)
    return tuple(outputs) if isinstance(arg, tuple) else outputs[0]


@dataclass(frozen=True)
class _TensorLocator:
    """Path to a literal input tensor below an ``EffectBlob`` root."""

    blob_path: tuple[int, ...]
    term_path: tuple[int, ...]

    def resolve(self, root: EffectBlob) -> Tensor:
        blob = root
        for child_idx in self.blob_path:
            blob = blob.blobs[child_idx]
        term: Any = blob.stmt
        for child_idx in self.term_path:
            if not isinstance(term, TermTree):
                raise TypeError("cached effect topology no longer matches")
            term = term.children[child_idx]
        if not (
            isinstance(term, Table)
            and isinstance(term.tns, Literal)
            and isinstance(term.tns.val, Tensor)
        ):
            raise TypeError("cached effect topology no longer matches")
        return term.tns.val


def _trace_blobs(root: EffectBlob):
    """Return EffectBlobs in exactly the order used by ``EffectBlob.trace``."""

    found: list[tuple[int, EffectBlob, tuple[int, ...]]] = []
    seen: set[int] = set()

    def visit(blob: EffectBlob, path: tuple[int, ...]):
        if id(blob) in seen:
            return
        seen.add(id(blob))
        found.append((blob.stamp, blob, path))
        for i, child in enumerate(blob.blobs):
            visit(child, path + (i,))

    visit(root, ())
    found.sort(key=lambda item: item[0])
    return found


def _locate_inputs(root: EffectBlob) -> dict[int, _TensorLocator]:
    """Find first-occurrence locators using ``extract_tensors``' post-order."""

    locators: dict[int, _TensorLocator] = {}

    def visit_term(term: Any, blob_path: tuple[int, ...], path: tuple[int, ...]):
        if isinstance(term, TermTree):
            for i, child in enumerate(term.children):
                visit_term(child, blob_path, path + (i,))
        if (
            isinstance(term, Table)
            and isinstance(term.tns, Literal)
            and isinstance(term.tns.val, Tensor)
        ):
            locators.setdefault(
                id(term.tns.val), _TensorLocator(blob_path, path)
            )

    for _, blob, blob_path in _trace_blobs(root):
        visit_term(blob.stmt, blob_path, ())
    return locators


@dataclass
class PreparedCompute:
    """The already-normalized Finch entry and its runtime input locations."""

    entry: tuple[
        Any,
        dict[Alias, TensorFType],
        dict[Alias, tuple[Field | None, ...]],
        Plan,
    ]
    locators: tuple[_TensorLocator, ...]
    input_ftypes: tuple[TensorFType, ...]

    def run_inputs(
        self, inputs: tuple[Tensor, ...], *, check_ftypes: bool = True
    ):
        """Run the compiled entry with its already extracted tensor bindings.

        Unlike :meth:`run`, this deliberately does not walk an ``EffectBlob``.
        It is used by Glam's second-stage Python lowering after a compute site
        has established which live Python values supply these bindings.
        """

        if check_ftypes and tuple(tns.ftype for tns in inputs) != self.input_ftypes:
            return _MISSING

        mod, binding_ftypes, binding_idxs, final_prgm = self.entry
        bindings = dict(zip(binding_ftypes.keys(), inputs, strict=False))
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

        for var, tns_ftype in binding_ftypes.items():
            if var in bindings:
                continue
            shape = tuple(binding_shapes.get(idx, 1) for idx in binding_idxs[var])
            if is_dynamic(tns_ftype.fill_value):
                assert fill_map is not None
                bindings[var] = tns_ftype.construct(
                    shape, fill_value=as_fill(fill_map[var]).as_dynamic()
                )
            else:
                bindings[var] = tns_ftype.construct(shape)

        return tuple(mod.main(*bindings.values()))

    def run(self, root: EffectBlob):
        try:
            inputs = tuple(locator.resolve(root) for locator in self.locators)
        except (IndexError, TypeError):
            return _MISSING
        return self.run_inputs(inputs)


def _prepare(prgm: Plan, root_ctx: EffectBlob, ctx) -> PreparedCompute | None:
    """Recover the just-populated Finch kernel-cache entry for a plan."""

    # Only schedulers exposing Finch's normalizer and an enabled executor cache
    # can supply a reusable compiled entry. Others keep ordinary compute.
    if not isinstance(ctx, LogicNormalizer) or not isinstance(ctx.ctx, LogicExecutor):
        return None
    executor = ctx.ctx
    if not executor.cache:
        return None

    stmt, bindings = normalize_names(prgm, {})
    stmt, bindings = extract_tensors(stmt, bindings)
    binding_ftypes = {var: val.ftype for var, val in bindings.items()}
    entry = executor.cached_kernels.get((stmt, tuple(binding_ftypes.items())))
    if entry is None:
        return None

    locators_by_tensor = _locate_inputs(root_ctx)
    try:
        locators = tuple(locators_by_tensor[id(tns)] for tns in bindings.values())
    except KeyError:
        return None
    return PreparedCompute(
        entry,
        locators,
        tuple(tns.ftype for tns in bindings.values()),
    )


def cached_compute(arg, site_id: str):
    """Compute ``arg`` using a per-site prepared-plan cache when possible."""

    _, outputs, lazy_args, lazy_arg_idxs = _split_args(arg)
    if not lazy_args:
        return finch_compute(arg)

    root_ctx = lazy_args[0].ctx.join(*[x.ctx for x in lazy_args[1:]])
    template = _sites().get(site_id)
    if template is not None:
        result = template.run(root_ctx)
        if result is not _MISSING:
            return _finish(arg, outputs, lazy_args, lazy_arg_idxs, result)

    # First execution, or a polymorphic site whose input type changed: preserve
    # Finch's normal semantics, then recover the cached compilation entry.
    prgm, root_ctx = _make_plan(lazy_args)
    ctx = get_default_scheduler()
    result = ctx(prgm)
    template = _prepare(prgm, root_ctx, ctx)
    if template is not None:
        _sites()[site_id] = template
    else:
        _sites().pop(site_id, None)
    return _finish(arg, outputs, lazy_args, lazy_arg_idxs, result)


def _contains_lazy(value: Any) -> bool:
    if isinstance(value, LazyTensor):
        return True
    if isinstance(value, tuple | list):
        return any(_contains_lazy(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_lazy(item) for item in value.values())
    return False


class CachedArrayNamespace:
    """Array-API proxy which caches calls that would otherwise be eager.

    Operations involving a ``LazyTensor`` keep their original implementation,
    so they retain Finch's fusion behavior. For an eager Finch operation we
    invoke the corresponding lazy operation and materialize it through the
    prepared-plan cache instead. The Python bytecode offset supplies a stable
    site identity for repeated calls in a generated Glam function.
    """

    def __init__(self, namespace, cache_namespace: str):
        self._namespace = namespace
        self._cache_namespace = cache_namespace

    def __getattr__(self, name: str):
        eager_fn = getattr(self._namespace, name)
        lazy_fn = getattr(finch_lazy, name, None)
        if not callable(eager_fn) or not callable(lazy_fn):
            return eager_fn

        @wraps(eager_fn)
        def cached_eager(*args, **kwargs):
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
            return cached_compute(lazy_result, site_id)

        return cached_eager


def cached_array_namespace(namespace, cache_namespace: str) -> CachedArrayNamespace:
    """Wrap a Finch Array-API namespace for a compiled Glam invocation."""

    return CachedArrayNamespace(namespace, cache_namespace)
