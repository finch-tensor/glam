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
from finch.autoschedule.optimize import optimize
from finch.autoschedule.tensor_stats import FDStatsFactory
from finch.compile_jl.compiler import FinchJLCompiler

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


class DebuggingLogicOptimizer(DefaultLogicOptimizer):
    def lower(self, prgm, bindings, stats, stats_factory):
        print("\n--- Logic Program Before Optimization ---")
        print(prgm)
        print("-" * 50)

        optimized, bindings = optimize(prgm, bindings)

        print("\n--- Logic Program After Optimization ---")
        print(optimized)
        print("-" * 50)

        return self.ctx(optimized, bindings, stats, stats_factory)


class DebuggingFinchJLCompiler(FinchJLCompiler):
    def __call__(self, prgm):
        print("\n--- Finch Notation Program ---")
        print(prgm)
        print("-" * 50)
        library = super().__call__(prgm)
        for name, kernel in library.kernel_dict.items():
            print(f"\n--- Compiled Julia Code for '{name}' ---")
            print(kernel.jl_code)
            print("-" * 40)
        return library


DEBUG_COMPILE_JULIA = DebuggingLogicNormalizer(
    LogicExecutor(
        DebuggingLogicOptimizer(
            DefaultLoopOrderer(
                FDFormatter(LogicCompiler(DebuggingFinchJLCompiler()))
            )
        ),
        stats_factory=FDStatsFactory(),
    )
)

set_default_scheduler(DEBUG_COMPILE_JULIA)


@compile(optimizations=[])
def bellman_ford_activeset(G, n, source=0, xp=np):
    D = xp.full(n, xp.inf)
    D[source] = 0.0
    active = xp.zeros(n, dtype=bool)
    active[source] = True
    t = 0
    while t < n and xp.any(active):
        # Relax edges only from active nodes
        D_active = xp.where(active, D, xp.inf)
        new_dists = xp.min(D_active[:, None] + G, axis=0)
        new_active = new_dists < D
        D = xp.minimum(D, new_dists)
        active = new_active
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
    def bellman_ford_activeset_raw(G, n, source=0, xp=np):
        D = xp.full(n, xp.inf)
        D[source] = 0.0
        active = xp.zeros(n, dtype=bool)
        active[source] = True
        t = 0
        while t < n and xp.any(active):
            # Relax edges only from active nodes
            D_active = xp.where(active, D, xp.inf)
            new_dists = xp.min(D_active[:, None] + G, axis=0)
            new_active = new_dists < D
            D = xp.minimum(D, new_dists)
            active = new_active
            t += 1
        return D

    transformed = insert_lazy_and_compute(
        parse_glam_function(bellman_ford_activeset_raw)
    )
    print("=== Transformed AST ===")
    print(ast.unparse(glam_function_to_python_ast(transformed)))
    print("=======================\n")

    n = len(large_adj_matrix)
    source = 0

    print(f"Adjacency Matrix ({n}x{n}):")
    print(large_adj_matrix)

    print("\nRunning Active-Set Bellman-Ford with Finch and compiled Julia backend...")
    bf_ft_result = bellman_ford_activeset(
        large_adj_matrix, n, source=source, xp=ft
    )
    bf_ft_arr = ft.to_numpy(bf_ft_result)
    print(f"\nActive-Set Bellman-Ford (xp=finch, source {source}): {bf_ft_arr}")

    scipy_bf = shortest_path(large_adj_matrix, method="BF", indices=source)
    print(f"SciPy reference:                                 {scipy_bf}")

    np.testing.assert_allclose(bf_ft_arr, scipy_bf)
    print("\nVerification successful: Active-set Bellman-Ford (Julia backend) matches SciPy exactly!")
