import ast
import math

from glam.frontend.parser import glam_function_to_python_ast, parse_glam_function
from glam.optimize import insert_lazy_and_compute, kernelize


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

    transformed = kernelize(insert_lazy_and_compute(parse_glam_function(active_set_loop)))
    generated = ast.unparse(glam_function_to_python_ast(transformed))

    assert "capture_compiled_kernel" in generated
    assert "run_compiled_kernel" in generated
    assert "if kernel_site_ready" in generated
    assert "begin_kernel_invocation" not in generated
    # The counter remains Python control flow, outside the compiled kernel.
    assert "t = t + 1\n        if kernel_site_ready" in generated
