import time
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
    set_default_scheduler,
)
from finch.autoschedule.tensor_stats import FDStatsFactory
from finch.compile_jl.compiler import FinchJLCompiler

from glam import compile

# Setup Julia compiled scheduler
JULIA_SCHEDULER = LogicExecutor(
    DefaultLogicOptimizer(
        DefaultLoopOrderer(
            FDFormatter(LogicCompiler(FinchJLCompiler()))
        )
    ),
    stats_factory=FDStatsFactory(),
)
set_default_scheduler(JULIA_SCHEDULER)


@compile(optimizations=[])
def bellman_ford_standard(G, n, max_iter, source=0, xp=np):
    D = xp.full(n, xp.inf)
    D[source] = 0.0
    t = 0
    while t < max_iter:
        D = xp.min(D[:, None] + G, axis=0)
        t += 1
    return D


@compile(optimizations=["active-set"])
def bellman_ford_auto_activeset(G, n, max_iter, source=0, xp=np):
    D = xp.full(n, xp.inf)
    D[source] = 0.0
    t = 0
    while t < max_iter:
        D = xp.min(D[:, None] + G, axis=0)
        t += 1
    return D


@compile(optimizations=[])
def bellman_ford_activeset(G, n, max_iter, source=0, xp=np):
    D = xp.full(n, xp.inf)
    D[source] = 0.0
    active = xp.zeros(n, dtype=bool)
    active[source] = True
    t = 0
    while t < max_iter and xp.any(active):
        D_active = xp.where(active, D, xp.inf)
        new_dists = xp.min(D_active[:, None] + G, axis=0)
        new_active = new_dists < D
        D = xp.minimum(D, new_dists)
        active = new_active
        t += 1
    return D


def load_bcsstk15():
    mtx_path = "/Users/joelmathew/core/projects/thesis/finch-tensor/bcsstk15/bcsstk15.mtx"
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


def run_benchmark():
    print("=" * 70)
    print("Benchmarking Bellman-Ford on SuiteSparse HB/bcsstk15")
    print("=" * 70)

    G, mat_sp, n = load_bcsstk15()
    print(f"Matrix: HB/bcsstk15 | Nodes (n): {n} | Non-zeros: {mat_sp.nnz}")
    source = 0

    # 1. Compute reference shortest paths using SciPy
    print("\nComputing SciPy reference shortest path...")
    t0 = time.perf_counter()
    scipy_dists = shortest_path(mat_sp, method="BF", indices=source)
    scipy_time = (time.perf_counter() - t0) * 1000.0
    print(f"  SciPy time: {scipy_time:.2f} ms")

    # Find exact diameter / iterations for bcsstk15
    D_test = np.full(n, np.inf)
    D_test[source] = 0.0
    active_test = np.zeros(n, dtype=bool)
    active_test[source] = True
    converge_iters = 0
    while converge_iters < n and np.any(active_test):
        D_act_test = np.where(active_test, D_test, np.inf)
        new_d = np.min(D_act_test[:, None] + G, axis=0)
        active_test = new_d < D_test
        D_test = np.minimum(D_test, new_d)
        converge_iters += 1
    print(f"  Graph converges in {converge_iters} iterations (source node {source})\n")

    # -------------------------------------------------------------
    # 1. Auto Active-Set Optimized Bellman-Ford (Standard BF + optimizations=["active-set"])
    # -------------------------------------------------------------
    print("-" * 70)
    print("1. Auto Active-Set Optimized BF (Standard BF with active-set opt)")
    print("-" * 70)

    # Warmup / JIT compilation
    t0 = time.perf_counter()
    res_ft_auto_act = bellman_ford_auto_activeset(G, n, n, source=source, xp=ft)
    jit_time_auto_act = (time.perf_counter() - t0) * 1000.0
    arr_ft_auto_act = ft.to_numpy(res_ft_auto_act)
    print(f"  First run (JIT + Execution): {jit_time_auto_act:.2f} ms")

    times_auto_act = []
    times_auto_act_with_numpy = []
    for _ in range(5):
        t0 = time.perf_counter()
        res = bellman_ford_auto_activeset(G, n, n, source=source, xp=ft)
        t_exec = (time.perf_counter() - t0) * 1000.0
        times_auto_act.append(t_exec)
        _ = ft.to_numpy(res)
        times_auto_act_with_numpy.append((time.perf_counter() - t0) * 1000.0)
    mean_auto_act = np.mean(times_auto_act)
    std_auto_act = np.std(times_auto_act)
    print(f"  Execution time without to_numpy (5 runs): {mean_auto_act:.2f} ms ± {std_auto_act:.2f} ms (min: {min(times_auto_act):.2f} ms)")
    print(f"  Execution time with to_numpy    (5 runs): {np.mean(times_auto_act_with_numpy):.2f} ms ± {np.std(times_auto_act_with_numpy):.2f} ms (min: {min(times_auto_act_with_numpy):.2f} ms)")

    # -------------------------------------------------------------
    # 2. Explicit Active-Set Bellman-Ford (Finch + Julia backend)
    # -------------------------------------------------------------
    print("-" * 70)
    print("2. Explicit Active-Set Bellman-Ford (Manually Written Active-Set)")
    print("-" * 70)

    # Warmup / JIT compilation
    t0 = time.perf_counter()
    res_ft_act = bellman_ford_activeset(G, n, n, source=source, xp=ft)
    jit_time_act = (time.perf_counter() - t0) * 1000.0
    arr_ft_act = ft.to_numpy(res_ft_act)
    print(f"  First run (JIT + Execution): {jit_time_act:.2f} ms")

    # Steady state timed runs
    times_act = []
    times_act_with_numpy = []
    for _ in range(5):
        t0 = time.perf_counter()
        res = bellman_ford_activeset(G, n, n, source=source, xp=ft)
        t_exec = (time.perf_counter() - t0) * 1000.0
        times_act.append(t_exec)
        _ = ft.to_numpy(res)
        times_act_with_numpy.append((time.perf_counter() - t0) * 1000.0)
    mean_act = np.mean(times_act)
    std_act = np.std(times_act)
    print(f"  Execution time without to_numpy (5 runs): {mean_act:.2f} ms ± {std_act:.2f} ms (min: {min(times_act):.2f} ms)")
    print(f"  Execution time with to_numpy    (5 runs): {np.mean(times_act_with_numpy):.2f} ms ± {np.std(times_act_with_numpy):.2f} ms (min: {min(times_act_with_numpy):.2f} ms)")

    # -------------------------------------------------------------
    # 3. Standard Bellman-Ford (Finch + Julia backend)
    # -------------------------------------------------------------
    print("-" * 70)
    print(f"3. Standard Bellman-Ford (No Active Set, {converge_iters} iterations)")
    print("-" * 70)

    # Warmup / JIT compilation
    t0 = time.perf_counter()
    res_ft_std = bellman_ford_standard(G, n, converge_iters, source=source, xp=ft)
    arr_ft_std = ft.to_numpy(res_ft_std)
    jit_time_std = (time.perf_counter() - t0) * 1000.0
    print(f"  First run (JIT + Execution): {jit_time_std:.2f} ms")

    # Steady state timed runs
    times_std = []
    for _ in range(5):
        t0 = time.perf_counter()
        res = bellman_ford_standard(G, n, converge_iters, source=source, xp=ft)
        _ = ft.to_numpy(res)
        times_std.append((time.perf_counter() - t0) * 1000.0)
    mean_std = np.mean(times_std)
    std_std = np.std(times_std)
    print(f"  Execution time (5 runs):     {mean_std:.2f} ms ± {std_std:.2f} ms (min: {min(times_std):.2f} ms)")

    # -------------------------------------------------------------
    # Accuracy Verification
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Verification against SciPy Reference")
    print("=" * 70)
    auto_act_match = np.allclose(arr_ft_auto_act, scipy_dists, equal_nan=True)
    act_match = np.allclose(arr_ft_act, scipy_dists, equal_nan=True)
    std_match = np.allclose(arr_ft_std, scipy_dists, equal_nan=True)
    print(f"  Auto Active-Set BF matches SciPy:     {auto_act_match}")
    print(f"  Explicit Active-Set BF matches SciPy: {act_match}")
    print(f"  Standard BF matches SciPy:           {std_match}")

    print("\n" + "=" * 70)
    print("Summary of Performance Comparison")
    print("=" * 70)
    print(f"  SciPy sparse BF:                      {scipy_time:8.2f} ms")
    print(f"  Standard Finch ({converge_iters} iters):            {mean_std:8.2f} ms")
    print(f"  Auto Active-Set Finch ({converge_iters} iters):      {mean_auto_act:8.2f} ms")
    print(f"  Explicit Active-Set Finch ({converge_iters} iters):  {mean_act:8.2f} ms")
    print(f"  Speedup of Auto Active-Set vs Std:    {mean_std / mean_auto_act:.2f}x")
    print("=" * 70)


if __name__ == "__main__":
    run_benchmark()
