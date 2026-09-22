from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from finch.autoschedule.default_schedulers import get_default_scheduler

from .frontend.parser import glam_function_to_python_function, parse_glam_function
from .optimize import active_set_optimization, insert_kernels, insert_lazy_and_compute


def _should_apply_optimization(
    opt_name: str, optimizations: str | Sequence[str] | None
) -> bool:
    """Check if a specific optimization pass should be applied."""
    if optimizations is None or optimizations == "all":
        return True
    if isinstance(optimizations, str):
        return optimizations == "all" or optimizations == opt_name
    return "all" in optimizations or opt_name in optimizations


def compile(
    f: Callable | None = None,
    /,
    ctx: Any = None,
    *,
    optimizations: str | Sequence[str] | None = "all",
) -> Any:
    """
    A decorator that marks a function for compilation and optimization.

    Parameters:
    - f: The function to be marked for compilation.
    - ctx: The scheduler to use for computation. Defaults to `get_default_scheduler()`.
    - optimizations: Which optimizations to apply.
        - 'all': Applies all optimizations (e.g., active-set).
        - 'active-set' or ['active-set']: Applies the active set optimization.
        - []: Disables optional optimizations (lazy and compute are always applied).

    Returns:
    - A transformed compiled Python function.

    Example usage:
    @compile
    def my_function(A, B):
        ...

    @compile(optimizations=["active-set"])
    def my_function(A, B):
        ...

    @compile(optimizations=[])
    def my_function(A, B):
        ...
    """

    def decorator(fn: Callable) -> Callable:
        nonlocal ctx
        if ctx is None:
            ctx = get_default_scheduler()
        glam_fn = parse_glam_function(fn)
        transformed_fn = glam_fn
        if _should_apply_optimization("active-set", optimizations):
            transformed_fn = active_set_optimization(transformed_fn)
        # lazy and compute is always applied
        transformed_fn = insert_lazy_and_compute(transformed_fn)
        # transformed_fn = insert_kernels(transformed_fn)
        return glam_function_to_python_function(transformed_fn)

    if f is not None and callable(f):
        return decorator(f)
    return decorator
