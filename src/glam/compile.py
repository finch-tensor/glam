from finch.autoschedule.default_schedulers import get_default_scheduler

from .frontend.parser import glam_function_to_python_function, parse_glam_function
from .optimize.dataflow import insert_lazy_and_compute


def compile(f, /, ctx=None):
    """
    A decorator that marks a function for compilation. This allows the
    function to be compiled and optimized for performance when called.

    Parameters:
    - f: The function to be marked for compilation. This function can use
        basic python control flow and operations (e.g. while, for, if). However,
        it shouldn't use more complex features like generators, classes, or recursion.
    - ctx: The scheduler to use for computation. Defaults to the result of
        `get_default_scheduler()`.

    Returns:
    - A transformed function that inserts defer and compute statements to do tracing
       and optimization.


    Example usage:
    @compile
    def my_function(A, B, C):
        D = A @ B
        while some_condition(D):
            D = D + C
        return D

    In this example, `my_function` will be transformed to include defer and compute
    statements, allowing it to be optimized and executed efficiently when called.
    def opt_my_function(A, B, C):
        A, B = defer(A), defer(B)
        D = A @ B
        D = compute(D)
        while some_condition(D):
            C = defer(C)
            D = D + C
            D = compute(D)
        D = compute(D)
        return D
    """
    if ctx is None:
        ctx = get_default_scheduler()
    glam_fn = parse_glam_function(f)
    transformed_fn = insert_lazy_and_compute(glam_fn)
    return glam_function_to_python_function(transformed_fn)
