import math
import time
import numpy as np
import scipy.io as sio
from scipy.sparse.csgraph import shortest_path

import finch as ft
from finch.compile_jl.interop import tensor_to_jl
from finch.compile_jl.runtime import JuliaOwnedTensor
from glam.algorithms.bellman_ford import bellman_ford_prgm
from glam.executor import GlamExecutor
from glam.ir.formats import scalar


# Each program finds the shortest paths from the node source.
BELLMAN_FORD_MANUAL_ACTIVESET = """
function bellman_ford_activeset(G, source, max_iter)
    D = Tensor(size(G, 0))
    D[source[]] = 0.0
    active_D = Tensor(size(G, 0))
    active_D[source[]] = true
    active_sets_have_values[] = true
    t[] = 0
    D_old = Tensor(size(G, 0))
    D_mask = Tensor(size(G, 0))
    while t[] < max_iter[] and active_sets_have_values[]
        D_old[i] = D[i]
        D_mask[j] min= where(active_D[i], D[i], Inf) + G[i, j]
        D[j] = min(D[j], D_mask[j])
        t[] = t[] + 1
        active_D[i] = D[i] != D_old[i]
        active_sets_have_values[] = false
        active_sets_have_values[] or= active_D[i]
    end
    return D
end

G: Tensor(Dense(SparseList(Element(Inf))))
source: Scalar(0)
max_iter: Scalar(0)
t: Scalar(0)
D: Tensor(Dense(Element(Inf)))
active_D: Tensor(Dense(Element(false)))
D_old: Tensor(Dense(Element(Inf)))
D_mask: Tensor(Dense(Element(Inf)))
active_sets_have_values: Scalar(false)
"""


def bellman_ford_standard(G, source):
    """Run the parsed GLAM Bellman-Ford program."""
    executor = GlamExecutor(bellman_ford_prgm)
    # The program returns D and the parents P; only D is compared.
    distances, _ = executor({"G": [G], "source": [scalar(source)]})
    return distances


def bellman_ford_standard_opt(G, source):
    """Run the parsed GLAM Bellman-Ford program with the active set pass."""
    executor = GlamExecutor(bellman_ford_prgm, optimize="all")
    # The program returns D and the parents P; only D is compared.
    distances, _ = executor({"G": [G], "source": [scalar(source)]})
    return distances


def bellman_ford_activeset(G, source, max_iter):
    """Run the parsed GLAM active-set Bellman-Ford program."""
    executor = GlamExecutor(BELLMAN_FORD_MANUAL_ACTIVESET)
    return executor(
        {"G": [G], "source": [scalar(source)], "max_iter": [scalar(max_iter)]}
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
    # Hand the kernels a tensor already in Julia, so no run pays for
    # translating G. Julia owns this storage outright rather than leasing it
    # from the runtime's pool, so releasing it is a no-op.
    G = JuliaOwnedTensor(G.ftype, G.shape, lambda _: None, tensor_to_jl(G), False)
    return G, mat, n


def benchmark_variant(
    name,
    kernel,
    program,
    G,
    args,
    optimize="",
):
    """Time the first run and the steady-state runs of a GLAM program, called
    with G and the scalars args."""
    print("-" * 70)
    print(f"{name} GLAM Bellman-Ford")
    print("-" * 70)

    # Warmup / JIT compilation.
    t0 = time.perf_counter()
    result = ft.to_numpy(kernel(G, *args))
    jit_time = (time.perf_counter() - t0) * 1000.0
    print(f"  First run (parse + JIT + execution): {jit_time:.2f} ms")

    # Steady-state timed runs. The executor is deliberately reused so parsing
    # and lowering setup are not included in the execution measurements.
    executor = GlamExecutor(program, optimize=optimize)
    # The scalars follow G in the order the program takes them.
    names = [alias.name for alias in executor.core_program.args]
    args = dict(zip(names, ([G], *([scalar(arg)] for arg in args)), strict=True))
    executor(args)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = ft.to_numpy(executor(args))
        times.append((time.perf_counter() - t0) * 1000.0)
    mean = np.mean(times)
    print(
        f"  Execution time (5 runs): {mean:.2f} ms ± {np.std(times):.2f} ms "
        f"(min: {min(times):.2f} ms)\n"
    )
    return result, mean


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

    arr_glam_std, mean_std = benchmark_variant(
        "Standard",
        bellman_ford_standard,
        bellman_ford_prgm,
        G,
        (source,),
    )
    arr_glam_opt, mean_opt = benchmark_variant(
        "Standard + active set pass",
        bellman_ford_standard_opt,
        bellman_ford_prgm,
        G,
        (source,),
        optimize="all",
    )
    arr_glam_active, mean_active = benchmark_variant(
        "Active-set",
        bellman_ford_activeset,
        BELLMAN_FORD_MANUAL_ACTIVESET,
        G,
        (source, converge_iters),
    )

    print("=" * 70)
    print("Verification")
    print("=" * 70)
    standard_vs_scipy = np.allclose(arr_glam_std, scipy_dists, equal_nan=True)
    opt_vs_scipy = np.allclose(arr_glam_opt, scipy_dists, equal_nan=True)
    active_vs_scipy = np.allclose(arr_glam_active, scipy_dists, equal_nan=True)
    print(f"  Standard GLAM matches SciPy:   {standard_vs_scipy}")
    print(f"  Standard + pass matches SciPy: {opt_vs_scipy}")
    print(f"  Active-set GLAM matches SciPy: {active_vs_scipy}")

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    for label, mean in (
        ("SciPy sparse BF:", scipy_time),
        (f"Standard GLAM ({converge_iters} iters):", mean_std),
        (f"Standard + active set pass ({converge_iters} iters):", mean_opt),
        (f"Active-set GLAM ({converge_iters} iters):", mean_active),
    ):
        print(f"  {label:<38} {mean:8.2f} ms")
    print("=" * 70)


if __name__ == "__main__":
    run_benchmark()
