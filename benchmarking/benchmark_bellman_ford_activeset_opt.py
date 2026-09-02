import ast
import time
from pathlib import Path
import numpy as np
import scipy.io as sio
from scipy.sparse.csgraph import shortest_path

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
from finch.autoschedule.optimize import optimize
from finch.autoschedule.tensor_stats import FDStatsFactory
from finch.compile_jl.compiler import FinchJLCompiler

from glam import compile
from glam.frontend.parser import (
    glam_function_to_python_ast,
    parse_glam_function,
)
from glam.optimize import (
    active_set_optimization,
    insert_lazy_and_compute,
)

# -----------------------------------------------------------------------------
# Julia Scheduler Setup
# -----------------------------------------------------------------------------
JULIA_SCHEDULER = LogicExecutor(
    DefaultLogicOptimizer(
        DefaultLoopOrderer(
            FDFormatter(LogicCompiler(FinchJLCompiler()))
        )
    ),
    stats_factory=FDStatsFactory(),
)
set_default_scheduler(JULIA_SCHEDULER)


# -----------------------------------------------------------------------------
# High-Level Function Definitions
# -----------------------------------------------------------------------------
# Standard Bellman-Ford without active-set optimization (optimizations=[])
@compile(optimizations=[])
def bellman_ford_standard(G, n, source=0, xp=np):
    D = xp.full(n, xp.inf)
    D[source] = 0.0
    t = 0
    while t < n:
        D = xp.min(D[:, None] + G, axis=0)
        t += 1
    return D


# Bellman-Ford with Active-Set Optimization automatically applied (optimizations=["active-set"])
@compile(optimizations=["active-set"])
def bellman_ford_active(G, n, source=0, xp=np):
    D = xp.full(n, xp.inf)
    D[source] = 0.0
    t = 0
    while t < n:
        D = xp.min(D[:, None] + G, axis=0)
        t += 1
    return D


# Raw uncompiled function for AST transformation inspection
def bellman_ford_raw(G, n, source=0, xp=np):
    D = xp.full(n, xp.inf)
    D[source] = 0.0
    t = 0
    while t < n:
        D = xp.min(D[:, None] + G, axis=0)
        t += 1
    return D


# -----------------------------------------------------------------------------
# Test Data
# -----------------------------------------------------------------------------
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


def load_bcsstk15():
    mtx_path = Path("/Users/joelmathew/core/projects/thesis/finch-tensor/bcsstk15/bcsstk15.mtx")
    if not mtx_path.exists():
        return None, None, 0
    mat = sio.mmread(mtx_path).tocsr()
    mat.data = np.abs(mat.data)
    mat.data[mat.data == 0] = 1.0
    n = mat.shape[0]

    # Create dense adjacency matrix with inf fill
    G = np.full((n, n), np.inf, dtype=np.float64)
    np.fill_diagonal(G, 0.0)
    coo = mat.tocoo()
    G[coo.row, coo.col] = coo.data
    G[coo.col, coo.row] = coo.data

    return G, mat, n


# -----------------------------------------------------------------------------
# AST Transformation Verification
# -----------------------------------------------------------------------------
def verify_ast_transformation():
    print("=" * 70)
    print("AST Transformation: Raw Bellman-Ford -> Active-Set Bellman-Ford")
    print("=" * 70)

    glam_ast = parse_glam_function(bellman_ford_raw)
    print("\n1. Original Input Function AST:")
    print("-" * 50)
    print(ast.unparse(glam_function_to_python_ast(glam_ast)))

    opt_ast = active_set_optimization(glam_ast)
    print("\n2. Transformed AST after Active-Set Optimization Pass:")
    print("-" * 50)
    print(ast.unparse(glam_function_to_python_ast(opt_ast)))

    lazy_ast = insert_lazy_and_compute(opt_ast)
    print("\n3. Final Transformed AST with Lazy/Compute Insertion:")
    print("-" * 50)
    print(ast.unparse(glam_function_to_python_ast(lazy_ast)))
    print("=" * 70)


# -----------------------------------------------------------------------------
# Benchmarking Execution
# -----------------------------------------------------------------------------
def run_benchmark():
    verify_ast_transformation()

    print("\n" + "=" * 70)
    print("Benchmarking on 6-node Graph")
    print("=" * 70)

    n_nodes = len(large_adj_matrix)
    source = 0

    print(f"Adjacency Matrix ({n_nodes}x{n_nodes}):")
    print(large_adj_matrix)

    # 1. SciPy Reference
    t0 = time.perf_counter()
    scipy_bf = shortest_path(large_adj_matrix, method="BF", indices=source)
    scipy_time = (time.perf_counter() - t0) * 1000.0
    print(f"\nSciPy reference:                     {scipy_bf} ({scipy_time:.3f} ms)")

    # 2. Active-Set Optimized Bellman-Ford (xp=ft, compiled Julia)
    print("\nRunning Active-Set Optimized Bellman-Ford (xp=finch)...")
    bf_act_res = bellman_ford_active(large_adj_matrix, n_nodes, source=source, xp=ft)
    bf_act_arr = ft.to_numpy(bf_act_res)
    print(f"Active-Set BF (xp=finch, source {source}): {bf_act_arr}")

    # 3. Standard Bellman-Ford (xp=ft, compiled Julia)
    print("\nRunning Standard Bellman-Ford (xp=finch)...")
    bf_std_res = bellman_ford_standard(large_adj_matrix, n_nodes, source=source, xp=ft)
    bf_std_arr = ft.to_numpy(bf_std_res)
    print(f"Standard BF (xp=finch, source {source}):   {bf_std_arr}")

    # Accuracy verification
    np.testing.assert_allclose(bf_act_arr, scipy_bf)
    np.testing.assert_allclose(bf_std_arr, scipy_bf)
    print("\nVerification successful: Both Active-Set and Standard match SciPy exactly!")

    # -------------------------------------------------------------------------
    # Benchmark on SuiteSparse HB/bcsstk15 if available
    # -------------------------------------------------------------------------
    G_bcss, mat_sp, n_bcss = load_bcsstk15()
    if G_bcss is not None:
        print("\n" + "=" * 70)
        print("Benchmarking on SuiteSparse HB/bcsstk15")
        print("=" * 70)
        print(f"Matrix: HB/bcsstk15 | Nodes (n): {n_bcss} | Non-zeros: {mat_sp.nnz}")

        # Compute reference
        t0 = time.perf_counter()
        scipy_dists = shortest_path(mat_sp, method="BF", indices=source)
        scipy_time = (time.perf_counter() - t0) * 1000.0
        print(f"SciPy reference time: {scipy_time:.2f} ms")

        # Warmup and Timed runs for Active-Set
        _ = bellman_ford_active(G_bcss, n_bcss, source=source, xp=ft)
        times_act = []
        for _ in range(5):
            t0 = time.perf_counter()
            res = bellman_ford_active(G_bcss, n_bcss, source=source, xp=ft)
            _ = ft.to_numpy(res)
            times_act.append((time.perf_counter() - t0) * 1000.0)

        mean_act = np.mean(times_act)
        std_act = np.std(times_act)
        print(f"Active-Set BF (5 runs): {mean_act:.2f} ms ± {std_act:.2f} ms (min: {min(times_act):.2f} ms)")

        # Verify
        act_match = np.allclose(ft.to_numpy(res), scipy_dists, equal_nan=True)
        print(f"Active-Set matches SciPy: {act_match}")


if __name__ == "__main__":
    run_benchmark()
