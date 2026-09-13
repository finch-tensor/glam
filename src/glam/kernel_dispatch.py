"""Runtime support for Glam's second-stage Julia-kernel lowering.

The first visit to a compute site has to build a Finch lazy graph: that is how
Finch discovers the scheduled Julia kernel.  Once discovered, the site records
which live Python tensors were the kernel inputs.  Future visits call the
already compiled ``mod.main`` directly, without constructing a lazy graph or
walking an ``EffectBlob``.
"""

from __future__ import annotations

from dataclasses import dataclass
from threading import local
from typing import Any

from finch.algebra.tensor import Tensor
from finch.interface.lazy import asarray

from .compute_cache import _MISSING, _sites, _split_args, cached_compute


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
class KernelSite:
    """One dynamically specialized call to a Finch Julia kernel."""

    prepared: Any
    # An input is either a position in the live-value tuple or a plan constant
    # (for example Finch's rank-0 ``Inf`` identity tensor).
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
        # ``kernel_site_ready`` validates these FTypes once at the beginning
        # of this compiled-function invocation. A loop then preserves the
        # specialization, so checking again here only adds Python overhead.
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
                else asarray(value, device=device)
            )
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
    compatible = all(isinstance(value, Tensor) for value in inputs) and (
        tuple(value.ftype for value in inputs) == site.prepared.input_ftypes
    )
    if compatible and epoch is not None:
        site.validated_epoch = epoch
    return compatible


def capture_compiled_kernel(
    arg: tuple[Any, ...], candidates: tuple[Any, ...], site_id: str
):
    """Materialize a lazy site once and retain its Julia input binding map."""

    result = cached_compute(arg, site_id)
    prepared = _sites().get(site_id)
    if prepared is None:
        return result

    _, _, lazy_args, lazy_arg_idxs = _split_args(arg)
    if not lazy_args:
        return result
    root = lazy_args[0].ctx.join(*[value.ctx for value in lazy_args[1:]])
    try:
        resolved = tuple(locator.resolve(root) for locator in prepared.locators)
    except (IndexError, TypeError):
        return result

    candidate_by_id = {
        id(value): index
        for index, value in enumerate(candidates)
        if isinstance(value, Tensor)
    }
    sources = tuple(candidate_by_id.get(id(value), value) for value in resolved)

    _kernel_sites()[site_id] = KernelSite(
        prepared=prepared,
        input_sources=sources,
        lazy_positions=tuple(lazy_arg_idxs),
        devices=tuple(value.device for value in lazy_args),
    )
    return result


def run_compiled_kernel(
    candidates: tuple[Any, ...], current_outputs: tuple[Any, ...], site_id: str
):
    """Invoke a captured Julia kernel and preserve non-lazy tuple members."""

    site = _kernel_sites().get(site_id)
    if site is None:
        raise RuntimeError(f"Julia kernel site {site_id!r} has not been captured")
    result = site.run(candidates, current_outputs)
    if result is _MISSING:
        # Signatures can legitimately become polymorphic.  Discard the stale
        # specialization; the generated function's slow branch will recapture.
        _kernel_sites().pop(site_id, None)
        raise RuntimeError("stale Glam Julia kernel specialization")
    return result
