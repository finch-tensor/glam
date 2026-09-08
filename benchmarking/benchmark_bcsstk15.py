import math
import time
import numpy as np
import scipy.io as sio
from scipy.sparse.csgraph import shortest_path

import finch as ft
from finch.algebra import ftype
from finch.codegen import NumpyBuffer
from finch.tensor import DenseLevel, ElementLevel, FiberTensor, SparseListLevel
from finch.autoschedule import (
    COMPILE_JULIA,
    set_default_scheduler,
    with_default_scheduler,
)

from glam import compile

# Setup Julia compiled scheduler
set_default_scheduler(COMPILE_JULIA)


def as_finch_csr_with_fill(matrix, fill_value):
    """Wrap a canonical SciPy CSR matrix with a nonzero implicit fill value."""
    if not matrix.has_canonical_format:
        matrix = matrix.copy()
        matrix.sum_duplicates()

    data = matrix.data
    indices = matrix.indices
    indptr = matrix.indptr
    index_type = ftype(indices.dtype)
    element_format = ft.element(
        fill_value=fill_value,
        element_type=ftype(data.dtype),
        position_type=index_type,
    )

    return FiberTensor(
        DenseLevel(
            SparseListLevel(
                ElementLevel(element_format, NumpyBuffer(data)),
                dimension=index_type(matrix.shape[1]),
                ptr=NumpyBuffer(indptr),
                idx=NumpyBuffer(indices),
            ),
            dimension=index_type(matrix.shape[0]),
        )
    )


@compile(optimizations=[])
def bellman_ford_standard(G, n, max_iter, xp, source=0):
    D = xp.full(n, math.inf)
    D = xp.where(xp.equal(xp.arange(n), source), 0.0, D)
    t = 0
    while t < max_iter:
        D = xp.minimum(D, xp.min(xp.expand_dims(D, 1) + G, axis=0))
        t += 1
    return D


@compile(optimizations=["active-set"])
def bellman_ford_auto_activeset(G, n, max_iter, xp, source=0):
    D = xp.full(n, math.inf)
    D = xp.where(xp.equal(xp.arange(n), source), 0.0, D)
    t = 0
    while t < max_iter:
        D = xp.min(xp.expand_dims(D, 1) + G, axis=0)
        t += 1
    return D


@compile(optimizations=[])
def bellman_ford_activeset(G, n, max_iter, xp, source=0):
    D = xp.full(n, math.inf)
    D = xp.where(xp.equal(xp.arange(n), source), 0.0, D)
    active = xp.zeros(n, dtype=bool)
    active = xp.where(xp.equal(xp.arange(n), source), True, active)
    t = 0
    while t < max_iter and xp.any(active):
        D_active = xp.where(active, D, math.inf)
        new_dists = xp.min(xp.expand_dims(D_active, 1) + G, axis=0)
        new_active = new_dists < D
        D = xp.minimum(D, new_dists)
        active = new_active
        t += 1
    return D


def load_bcsstk15():
    mtx_path = "/Users/joelmathew/core/projects/thesis/benchmark-graphs/bcsstk15.mtx"
    mat = sio.mmread(mtx_path).tocsr()
    mat.data = np.abs(mat.data)
    mat.data[mat.data == 0] = 1.0
    mat.indices = mat.indices.astype(np.int64)
    mat.indptr = mat.indptr.astype(np.int64)
    n = mat.shape[0]

    # A sparse matrix's implicit zero denotes an absent edge, which must have
    # infinite cost for shortest-path relaxation rather than zero cost.
    G = as_finch_csr_with_fill(mat, math.inf)
    return G, mat, n


def run_benchmark():
    with with_default_scheduler(COMPILE_JULIA):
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

        # Graph diameter / convergence iterations for bcsstk15 from source 0
        converge_iters = 39
        print(f"  Graph converges in {converge_iters} iterations (source node {source})\n")

        # -------------------------------------------------------------
        # 1. Auto Active-Set Optimized Bellman-Ford (Standard BF + optimizations=["active-set"])
        # -------------------------------------------------------------
        print("-" * 70)
        print("1. Auto Active-Set Optimized BF (Standard BF with active-set opt)")
        print("-" * 70)

        # Warmup / JIT compilation
        t0 = time.perf_counter()
        res_ft_auto_act = bellman_ford_auto_activeset(G, n, n, ft, source=source)
        jit_time_auto_act = (time.perf_counter() - t0) * 1000.0
        arr_ft_auto_act = ft.to_numpy(res_ft_auto_act)
        print(f"  First run (JIT + Execution): {jit_time_auto_act:.2f} ms")

        times_auto_act = []
        for _ in range(5):
            t0 = time.perf_counter()
            res = bellman_ford_auto_activeset(G, n, n, ft, source=source)
            times_auto_act.append((time.perf_counter() - t0) * 1000.0)
        mean_auto_act = np.mean(times_auto_act)
        std_auto_act = np.std(times_auto_act)
        print(f"  Execution time (5 runs): {mean_auto_act:.2f} ms ± {std_auto_act:.2f} ms (min: {min(times_auto_act):.2f} ms)")

        # -------------------------------------------------------------
        # 2. Explicit Active-Set Bellman-Ford (Finch + Julia backend)
        # -------------------------------------------------------------
        print("-" * 70)
        print("2. Explicit Active-Set Bellman-Ford (Manually Written Active-Set)")
        print("-" * 70)

        # Warmup / JIT compilation
        t0 = time.perf_counter()
        res_ft_act = bellman_ford_activeset(G, n, n, ft, source=source)
        jit_time_act = (time.perf_counter() - t0) * 1000.0
        arr_ft_act = ft.to_numpy(res_ft_act)
        print(f"  First run (JIT + Execution): {jit_time_act:.2f} ms")

        # Steady state timed runs
        times_act = []
        for _ in range(5):
            t0 = time.perf_counter()
            res = bellman_ford_activeset(G, n, n, ft, source=source)
            times_act.append((time.perf_counter() - t0) * 1000.0)
        mean_act = np.mean(times_act)
        std_act = np.std(times_act)
        print(f"  Execution time (5 runs): {mean_act:.2f} ms ± {std_act:.2f} ms (min: {min(times_act):.2f} ms)")

        # -------------------------------------------------------------
        # 3. Standard Bellman-Ford (Finch + Julia backend)
        # -------------------------------------------------------------
        print("-" * 70)
        print(f"3. Standard Bellman-Ford (No Active Set, {converge_iters} iterations)")
        print("-" * 70)

        # Warmup / JIT compilation
        t0 = time.perf_counter()
        res_ft_std = bellman_ford_standard(G, n, converge_iters, ft, source=source)
        arr_ft_std = ft.to_numpy(res_ft_std)
        jit_time_std = (time.perf_counter() - t0) * 1000.0
        print(f"  First run (JIT + Execution): {jit_time_std:.2f} ms")

        # Steady state timed runs
        times_std = []
        for _ in range(5):
            t0 = time.perf_counter()
            res = bellman_ford_standard(G, n, converge_iters, ft, source=source)
            _ = ft.to_numpy(res)
            times_std.append((time.perf_counter() - t0) * 1000.0)
        mean_std = np.mean(times_std)
        std_std = np.std(times_std)
        print(f"  Execution time (5 runs):     {mean_std:.2f} ms ± {std_std:.2f} ms (min: {min(times_std):.2f} ms)")

        # -------------------------------------------------------------
        # Accuracy Verification
        # -------------------------------------------------------------
        print("\n" + "=" * 70)
        print("Verification")
        print("=" * 70)
        auto_vs_scipy = np.allclose(arr_ft_auto_act, scipy_dists, equal_nan=True)
        explicit_vs_scipy = np.allclose(arr_ft_act, scipy_dists, equal_nan=True)
        standard_vs_scipy = np.allclose(arr_ft_std, scipy_dists, equal_nan=True)
        auto_vs_explicit = np.allclose(arr_ft_auto_act, arr_ft_act, equal_nan=True)
        auto_vs_std = np.allclose(arr_ft_auto_act, arr_ft_std, equal_nan=True)
        print(f"  Auto Active-Set matches SciPy:          {auto_vs_scipy}")
        print(f"  Explicit Active-Set matches SciPy:      {explicit_vs_scipy}")
        print(f"  Standard Finch matches SciPy:            {standard_vs_scipy}")
        print(f"  Auto Active-Set matches Explicit Active-Set: {auto_vs_explicit}")
        print(f"  Auto Active-Set matches Standard Finch:      {auto_vs_std}")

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
