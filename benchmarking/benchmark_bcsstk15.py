import math
import time
from contextlib import contextmanager
import numpy as np
import scipy.io as sio
from scipy.sparse.csgraph import shortest_path

import finch as ft
from finch.autoschedule import (
    COMPILE_JULIA,
    set_default_scheduler,
    with_default_scheduler,
)
from finch.compile_jl.compiler import FinchJLKernel

from glam import compile

# Setup Julia compiled scheduler
set_default_scheduler(COMPILE_JULIA)


@contextmanager
def recycle_auto_activeset_outputs():
    """Experimentally recycle Julia-backed auto-active-set output buffers.

    Glam currently creates Python output tensors for each scheduled operation.
    ``JuliaBufferContext`` can only cache the exact object passed to it, so the
    newly allocated relaxation outputs are re-wrapped on every iteration even
    though the generated kernel overwrites all three.  This benchmark-only
    hook ping-pongs the two state outputs and retains one scratch output.

    This intentionally recognizes only the generated auto-active-set kernels
    used below; it is not a general buffer-reuse implementation.  In
    particular, the original kernel call still recovers its Julia results as
    Python wrappers.  That keeps the experiment semantically conservative
    while removing the avoidable Python-to-Julia output wrapping.
    """

    original_call = FinchJLKernel.__call__
    state = {}

    def other_buffer(current, buffers, kind):
        if current is buffers[0]:
            return 1
        if current is buffers[1]:
            return 0
        raise RuntimeError(f"Lost {kind} buffer identity in recycler")

    def recycled_call(self, *args):
        # Relaxation signature:
        # (D, active, inactive_distance, G, tentative, next_D, next_active)
        if len(args) == 7 and getattr(args[3], "ndim", None) == 2:
            record = state.get("relax")
            if record is None:
                result = original_call(self, *args)
                # State inputs and Julia-backed returned outputs make the two
                # ping-pong buffers.  ``tentative`` is fully overwritten, so
                # one scratch tensor is sufficient.
                state["relax"] = {
                    "distances": [args[0], result[0]],
                    "actives": [args[1], result[1]],
                    "scratch": args[4],
                    "inactive_distance": args[2],
                }
                return result

            distance_idx = other_buffer(args[0], record["distances"], "distance")
            active_idx = other_buffer(args[1], record["actives"], "active")
            recycled_args = (
                args[0],
                args[1],
                record["inactive_distance"],
                args[3],
                record["scratch"],
                record["distances"][distance_idx],
                record["actives"][active_idx],
            )
            result = original_call(self, *recycled_args)
            # The original call recovers fresh Python views of the Julia
            # outputs.  Keep those views: Python-created output wrappers do
            # not reflect Julia writes, whereas these do.
            record["distances"][distance_idx] = result[0]
            record["actives"][active_idx] = result[1]
            return result

        # ``any(active)`` takes a vector and a rank-0 output.  Its recovered
        # Julia-backed result can be supplied as the following iteration's
        # output buffer.
        if (
            len(args) == 2
            and getattr(args[0], "ndim", None) == 1
            and getattr(args[1], "ndim", None) == 0
        ):
            output = state.get("any_output", args[1])
            result = original_call(self, args[0], output)
            state["any_output"] = result[0]
            return result

        return original_call(self, *args)

    FinchJLKernel.__call__ = recycled_call
    try:
        yield
    finally:
        FinchJLKernel.__call__ = original_call


def bellman_ford_auto_activeset_recycled(G, n, max_iter, xp, source=0):
    """Run the benchmark-only Julia output-buffer recycler experiment."""
    with recycle_auto_activeset_outputs():
        return bellman_ford_auto_activeset(G, n, max_iter, xp, source=source)


# Correctness-check note: the Julia scheduler may return a SparseHash result.
# `ft.to_numpy` only reshapes a tensor's physical value buffer, so it does not
# preserve SparseHash logical index order. Reformat such results to a dense
# tensor in Julia before comparing them with SciPy.
@compile(optimizations=[])
def bellman_ford_standard(G, n, max_iter, xp, source=0):
    D = xp.full(n, math.inf)
    D = xp.where(xp.equal(xp.arange(n), source), 0.0, D)
    t = 0
    while t < max_iter:
        D = xp.min(xp.expand_dims(D, 1) + G, axis=0)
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
    mat.sum_duplicates()
    # Keep zero-cost self-edges as explicitly stored sparse entries; do not
    # call eliminate_zeros() after this assignment.
    mat.setdiag(np.zeros(mat.shape[0], dtype=mat.dtype))
    mat.sort_indices()
    # The Julia kernels use Int64 sparse coordinates.  SciPy commonly loads
    # Matrix Market data with Int32 indices, which otherwise produces a kernel
    # signature mismatch for the Dense(SparseList) representation.
    mat.indices = mat.indices.astype(np.int64, copy=False)
    mat.indptr = mat.indptr.astype(np.int64, copy=False)
    n = mat.shape[0]

    # Materialize CSR as Dense(SparseList) with Inf implicit fill: absent edges
    # have infinite cost while the explicitly stored zero-cost diagonal remains
    # available to the min-plus update.
    graph_format = ft.fiber_tensor(ft.dense(ft.sparse_list(ft.element(math.inf))))
    G = ft.asarray(mat, format=graph_format)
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

        # Benchmark-only experiment: recycle the dead Julia-backed outputs
        # between iterations.  The ordinary auto-active-set timing above
        # remains the baseline.
        times_auto_act_recycled = []
        for _ in range(5):
            t0 = time.perf_counter()
            res_auto_act_recycled = bellman_ford_auto_activeset_recycled(
                G, n, n, ft, source=source
            )
            times_auto_act_recycled.append((time.perf_counter() - t0) * 1000.0)
        arr_ft_auto_act_recycled = ft.to_numpy(res_auto_act_recycled)
        mean_auto_act_recycled = np.mean(times_auto_act_recycled)
        std_auto_act_recycled = np.std(times_auto_act_recycled)
        print(
            "  Experimental recycled-output time (5 runs): "
            f"{mean_auto_act_recycled:.2f} ms ± {std_auto_act_recycled:.2f} ms "
            f"(min: {min(times_auto_act_recycled):.2f} ms)"
        )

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
        recycled_auto_vs_scipy = np.allclose(
            arr_ft_auto_act_recycled, scipy_dists, equal_nan=True
        )
        explicit_vs_scipy = np.allclose(arr_ft_act, scipy_dists, equal_nan=True)
        standard_vs_scipy = np.allclose(arr_ft_std, scipy_dists, equal_nan=True)
        auto_vs_explicit = np.allclose(arr_ft_auto_act, arr_ft_act, equal_nan=True)
        auto_vs_std = np.allclose(arr_ft_auto_act, arr_ft_std, equal_nan=True)
        print(f"  Auto Active-Set matches SciPy:          {auto_vs_scipy}")
        print(
            "  Recycled Auto Active-Set matches SciPy: "
            f"{recycled_auto_vs_scipy}"
        )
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
        print(f"  Recycled Auto Active-Set Finch ({converge_iters} iters): {mean_auto_act_recycled:8.2f} ms")
        print(f"  Explicit Active-Set Finch ({converge_iters} iters):  {mean_act:8.2f} ms")
        print(f"  Speedup of Auto Active-Set vs Std:    {mean_std / mean_auto_act:.2f}x")
        print("=" * 70)


if __name__ == "__main__":
    run_benchmark()
