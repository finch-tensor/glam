import ast
import numpy as np
import finch as ft
from finch.autoschedule import (
    DefaultLogicOptimizer,
    DefaultLoopOrderer,
    FDFormatter,
    LogicCompiler,
    LogicExecutor,
    LogicNormalizer,
    normalize_names,
    set_default_scheduler,
)
from finch.autoschedule.tensor_stats import FDStatsFactory
from finch.compile_jl.compiler import FinchJLCompiler
from finch.finch_logic import LogicSimplify
import finch.finch_logic.simplification as simplification

from glam import compile
from glam.frontend.dataflow import insert_lazy_and_compute
from glam.frontend.parser import (
    glam_function_to_python_ast,
    parse_glam_function,
)


class DebuggingLogicNormalizer(LogicNormalizer):
    def lower(self, prgm, bindings=None):
        root, bindings = normalize_names(prgm, bindings or {})
        print("\n--- Initial Logic Program (Normalized Names) ---")
        print(root)
        print("-" * 50)
        return self.ctx(root, bindings)


class DebuggingLogicSimplify(LogicSimplify):
    def lower(self, prgm, bindings, stats, stats_factory):
        print("\n--- Logic Program Before Simplification ---")
        print(prgm)
        print("-" * 43)

        simplified = simplification.simplify_logic(prgm)

        print("\n--- Logic Program After Simplification ---")
        print(simplified)
        print("-" * 42)

        return self.ctx(simplified, bindings, stats, stats_factory)


class DebuggingFinchJLCompiler(FinchJLCompiler):
    def __call__(self, prgm):
        library = super().__call__(prgm)
        for name, kernel in library.kernel_dict.items():
            print(f"\n--- Compiled Julia Code for '{name}' ---")
            print(kernel.jl_code)
            print("-" * 40)
        return library


DEBUG_COMPILE_JULIA = DebuggingLogicNormalizer(
    LogicExecutor(
        DefaultLogicOptimizer(
            DebuggingLogicSimplify(
                DefaultLoopOrderer(
                    FDFormatter(LogicCompiler(DebuggingFinchJLCompiler()))
                )
            )
        ),
        stats_factory=FDStatsFactory(),
    )
)

set_default_scheduler(DEBUG_COMPILE_JULIA)


@compile
def add_tensors(A, B, C):
    A += B
    D = C + A
    return A, D


if __name__ == "__main__":
    print("=== Transformed Source Code (Annotated with lazy/compute) ===")

    def add_tensors_raw(A, B, C):
        A += B
        D = C + A
        return A, D

    transformed = insert_lazy_and_compute(parse_glam_function(add_tensors_raw))
    print(ast.unparse(glam_function_to_python_ast(transformed)))
    print("=============================================================\n")

    A = ft.asarray(np.array([[1, 2], [3, 4]], dtype=np.int64))
    B = ft.asarray(np.array([[5, 6], [7, 8]], dtype=np.int64))
    C = ft.asarray(np.array([[10, 10], [10, 10]], dtype=np.int64))

    print("Running compiled addition returning both A and D...")
    res_A, res_D = add_tensors(A, B, C)

    print("\nResult A:")
    print(ft.to_numpy(res_A))
    print("\nResult D:")
    print(ft.to_numpy(res_D))
