import ast
import math

from glam.frontend.parser import glam_function_to_python_ast, parse_glam_function
from glam.optimize import insert_kernels, insert_lazy_and_compute
from glam.nodes import Assign, Call, Literal


def active_set_loop(G, n, max_iter, xp):
    active = xp.full(n, True, dtype=bool)
    distance = xp.full(n, math.inf)
    t = 0
    while t < max_iter:
        previous = distance
        distance = xp.minimum(
            distance,
            xp.min(xp.expand_dims(xp.where(active, distance, math.inf), 1) + G, axis=0),
        )
        active = distance != previous
        t = t + 1
    return distance


def test_loop_compute_site_has_direct_julia_kernel_fast_path():
    """The warmup path remains available, but later trips skip lazy graph build."""

    transformed = insert_kernels(insert_lazy_and_compute(parse_glam_function(active_set_loop)))
    generated = ast.unparse(glam_function_to_python_ast(transformed))

    assert "capture_compiled_kernel" in generated
    assert "run_compiled_kernel" in generated
    assert "if kernel_site_ready" in generated
    assert "begin_kernel_invocation" not in generated
    # The counter remains Python control flow, outside the compiled kernel.
    assert "t = t + 1\n        if kernel_site_ready" in generated


def condition_requires_materialized_value(xp, n):
    active = xp.full(n, True, dtype=bool)
    while xp.any(active):
        active = xp.logical_not(active)
    return active


def test_condition_values_are_computed_without_control_uses():
    """The predecessor's liveness alone materializes a loop-condition value."""

    transformed = insert_lazy_and_compute(parse_glam_function(condition_requires_materialized_value))
    body = transformed.body.body
    while_index = next(index for index, stmt in enumerate(body) if stmt.__class__.__name__ == "While")
    preceding = body[while_index - 1]

    assert isinstance(preceding, Assign)
    assert isinstance(preceding.rhs, Call)
    assert isinstance(preceding.rhs.fn, Literal)
    assert preceding.rhs.fn.val.__name__ == "compute_with_site_id"


def mixed_eager_and_lazy_loop(A, n, xp):
    t = 0
    while t < n:
        A = xp.logical_not(A)
        t = math.floor(t) + 1
    return A


def test_unclassified_eager_work_prevents_outlining():
    """A non-scalar Python call is not silently skipped by the fast path."""

    transformed = insert_kernels(insert_lazy_and_compute(parse_glam_function(mixed_eager_and_lazy_loop)))
    generated = ast.unparse(glam_function_to_python_ast(transformed))

    assert "run_compiled_kernel" not in generated
    assert "capture_compiled_kernel" not in generated
