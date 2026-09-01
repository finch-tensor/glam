import ast
import numpy as np
import finch as ft
from scipy.sparse.csgraph import shortest_path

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
from glam.frontend.parser import (
    glam_function_to_python_ast,
    parse_glam_function,
)
from glam.optimize import insert_lazy_and_compute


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
def bellman_ford(G, n, source=0, xp=np):
    D = xp.full(n, xp.inf)
    D[source] = 0.0
    t = 0
    while t < n:
        D = xp.minimum(D, xp.min(D[:, None] + G, axis=0))
        t += 1
    return D


# 6-node weighted directed graph
inf = np.inf
large_adj_matrix = np.array([
    #  0    1    2    3    4    5
    [0.0, 4.0, 2.0, inf, inf, inf],  # 0
    [inf, 0.0, inf, 10.0, inf, inf],  # 1
    [inf, 1.0, 0.0, inf, 3.0, inf],  # 2
    [inf, inf, inf, 0.0, inf, 11.0],  # 3
    [inf, inf, inf, 4.0, 0.0, 8.0],  # 4
    [inf, inf, inf, inf, inf, 0.0],  # 5
])

if __name__ == "__main__":
    def bellman_ford_raw(G, n, source=0, xp=np):
        D = xp.full(n, xp.inf)
        D[source] = 0.0
        t = 0
        while t < n:
            D = xp.minimum(D, xp.min(D[:, None] + G, axis=0))
            t += 1
        return D

    transformed = insert_lazy_and_compute(parse_glam_function(bellman_ford_raw))
    print("=== Transformed AST ===")
    print(ast.unparse(glam_function_to_python_ast(transformed)))
    print("=======================\n")

    n = len(large_adj_matrix)
    source = 0

    print(f"Adjacency Matrix ({n}x{n}):")
    print(large_adj_matrix)

    # Run with Finch as xp under the Julia backend
    print("\nRunning Bellman-Ford with Finch and compiled Julia backend...")
    bf_ft_result = bellman_ford(large_adj_matrix, n, source=source, xp=ft)
    bf_ft_arr = ft.to_numpy(bf_ft_result)
    print(f"\nBellman-Ford (xp=finch, source {source}): {bf_ft_arr}")

    # Reference verification against SciPy
    scipy_bf = shortest_path(large_adj_matrix, method="BF", indices=source)
    print(f"SciPy reference:                         {scipy_bf}")

    np.testing.assert_allclose(bf_ft_arr, scipy_bf)
    print("\nVerification successful: Compiled Julia backend matches SciPy exactly!")
