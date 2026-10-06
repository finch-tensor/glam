import math
import time
import numpy as np
import scipy.io as sio
from scipy.sparse.csgraph import shortest_path

import finch as ft
from glam.executor import GlamExecutor


BELLMAN_FORD_STANDARD_GLAM = """
function bellman_ford_standard(G, n, max_iter, source)
    D[i] = full(n[], Inf)
    D[i] = where(equal(arange(n[]), source[]), 0.0, D[i])
    t[] = 0
    while t[] < max_iter[]
        D[j] min= D[i] + G[i, j]
        t[] = t[] + 1
    end
    return D
end
"""


BELLMAN_FORD_ACTIVESET_GLAM = """
function bellman_ford_activeset(G, n, max_iter, source)
    D[i] = full(n[], Inf)
    D[i] = where(equal(arange(n[]), source[]), 0.0, D[i])
    active_D[i] = full(n[], False)
    active_D[i] = where(equal(arange(n[]), source[]), True, active_D[i])
    active_sets_have_values[] = True
    t[] = 0
    while t[] < max_iter[] and active_sets_have_values[]
        D_old[i] = D[i]
        D_mask[j] min= where(active_D[i], D[i], Inf) + G[i, j]
        D[j] = min(D_mask[j], D[j])
        t[] = t[] + 1
        active_D[i] = D[i] != D_old[i]
        active_sets_have_values[] = False
        active_sets_have_values[] or= active_D[i]
    end
    return D
end
"""


def bellman_ford_standard(G, n, max_iter, source=0):
    """Run the parsed GLAM Bellman-Ford program."""
    executor = GlamExecutor(BELLMAN_FORD_STANDARD_GLAM)
    return executor(
        G, ft.Scalar(n), ft.ConstantScalar(max_iter), ft.ConstantScalar(source)
    )


def bellman_ford_activeset(G, n, max_iter, source=0):
    """Run the parsed GLAM active-set Bellman-Ford program."""
    executor = GlamExecutor(BELLMAN_FORD_ACTIVESET_GLAM)
    return executor(
        G, ft.Scalar(n), ft.ConstantScalar(max_iter), ft.ConstantScalar(source)
    )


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
    G = ft.FiberTensor.from_scipy_csr(mat)
    G.lvl.lvl.lvl._format = G.lvl.lvl.lvl._format.with_fill(
        np.asarray(math.inf, dtype=mat.data.dtype)[()]
    )
    return G, mat, n


def run_benchmark():
    print("=" * 70)
    print("Benchmarking GLAM Bellman-Ford on SuiteSparse HB/bcsstk15")
    print("=" * 70)

    G, mat_sp, n = load_bcsstk15()
    print(f"Matrix: HB/bcsstk15 | Nodes (n): {n} | Non-zeros: {mat_sp.nnz}")
    source = 0

    # Compute a reference shortest path using SciPy.
    print("\nComputing SciPy reference shortest path...")
    t0 = time.perf_counter()
    scipy_dists = shortest_path(mat_sp, method="BF", indices=source)
    scipy_time = (time.perf_counter() - t0) * 1000.0
    print(f"  SciPy time: {scipy_time:.2f} ms")

    # Graph diameter / convergence iterations for bcsstk15 from source 0.
    converge_iters = 39
    print(f"  Graph converges in {converge_iters} iterations (source node {source})\n")

    print("-" * 70)
    print(f"Standard GLAM Bellman-Ford (No Active Set, {converge_iters} iterations)")
    print("-" * 70)

    # Warmup / JIT compilation.
    t0 = time.perf_counter()
    res_glam_std = bellman_ford_standard(G, n, converge_iters, source=source)
    arr_glam_std = ft.to_numpy(res_glam_std)
    jit_time_std = (time.perf_counter() - t0) * 1000.0
    print(f"  First run (parse + JIT + execution): {jit_time_std:.2f} ms")

    # Steady-state timed runs. The executor is deliberately reused so parsing
    # and lowering setup are not included in the execution measurements.
    executor = GlamExecutor(BELLMAN_FORD_STANDARD_GLAM)
    executor(
        G,
        ft.Scalar(n),
        ft.ConstantScalar(converge_iters),
        ft.ConstantScalar(source),
    )
    times_std = []
    for _ in range(5):
        t0 = time.perf_counter()
        res = executor(
            G,
            ft.Scalar(n),
            ft.ConstantScalar(converge_iters),
            ft.ConstantScalar(source),
        )
        _ = ft.to_numpy(res)
        times_std.append((time.perf_counter() - t0) * 1000.0)
    mean_std = np.mean(times_std)
    std_std = np.std(times_std)
    print(f"  Execution time (5 runs): {mean_std:.2f} ms ± {std_std:.2f} ms (min: {min(times_std):.2f} ms)")

    print("\n" + "=" * 70)
    print("Verification")
    print("=" * 70)
    standard_vs_scipy = np.allclose(arr_glam_std, scipy_dists, equal_nan=True)
    print(f"  Standard GLAM matches SciPy: {standard_vs_scipy}")

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"  SciPy sparse BF:                     {scipy_time:8.2f} ms")
    print(f"  Standard GLAM ({converge_iters} iters):          {mean_std:8.2f} ms")
    print("=" * 70)


if __name__ == "__main__":
    run_benchmark()
