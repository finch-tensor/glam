import time
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.sparse.csgraph import shortest_path

import finch as ft
from finch.compile_jl.interop import tensor_to_jl
from finch.compile_jl.runtime import JuliaOwnedTensor
from glam.algorithms import bfs_prgm
from glam.executor import GlamExecutor, GlamJuliaExecutor
from glam.ir.formats import scalar


def bfs_push_only(G, n, source=0):
    """Run the parsed GLAM push-only BFS program."""
    executor = GlamExecutor(bfs_prgm, optimize="")
    return executor({"G": [G], "source": [scalar(source)]})


def bfs_auto_push_pull(G, n, source=0):
    """Run the push-only program with InsertPushPullTraversal."""
    executor = GlamExecutor(bfs_prgm, optimize="all")
    return executor({"G": [G], "source": [scalar(source)]})


def bfs_auto_push_pull_given_transpose(G, G_T, n, source=0):
    """Run the push-only program with InsertPushPullTraversal, given G_T, so
    the transpose it takes of G returns G_T."""
    executor = GlamExecutor(bfs_prgm, optimize="all")
    return executor({"G": [G, (G_T, (1, 0))], "source": [scalar(source)]})


# The push-pull module glam.utils.dump_benchmark_kernels writes, compiled with
# G's transpose provided.
BFS_PUSH_PULL_MODULE = (
    Path(__file__).parents[2] / "compiled_kernels/bfs/push-pull/bfs.jl"
)


def make_julia_executor(program, optimize):
    """A GlamJuliaExecutor of the dumped push-pull module; program and
    optimize are ignored, as the module is already compiled."""
    return GlamJuliaExecutor(BFS_PUSH_PULL_MODULE)


def bfs_from_julia_module(G, G_T, n, source=0):
    """Run the dumped push-pull module, given G_T, without compiling."""
    executor = GlamJuliaExecutor(BFS_PUSH_PULL_MODULE)
    return executor({"G": [G, (G_T, (1, 0))], "source": [scalar(source)]})


def load_soc_epinions1():
    mtx_path = "/Users/joelmathew/core/projects/thesis/benchmark-graphs/soc-Epinions1.mtx"
    mat = sio.mmread(mtx_path).tocsr()
    # Symmetrize, as GlamBenchmarks/graphs/run_graphs.jl does.
    mat = (mat + mat.T).astype(bool).tocsr()
    n = mat.shape[0]
    G = to_julia_tensor(mat)
    G_T = to_julia_tensor(mat.T.tocsr())
    return G, G_T, mat, n


def to_julia_tensor(mat):
    """Materialize a CSR matrix as a Julia-owned Dense(SparseList) tensor."""
    mat.sort_indices()
    # The Julia kernels use Int64 sparse coordinates.  SciPy commonly loads
    # Matrix Market data with Int32 indices, which otherwise produces a kernel
    # signature mismatch for the Dense(SparseList) representation.
    mat.indices = mat.indices.astype(np.int64, copy=False)
    mat.indptr = mat.indptr.astype(np.int64, copy=False)
    # Materialize CSR as Dense(SparseList) with false implicit fill.
    tns = ft.FiberTensor.from_scipy_csr(mat)
    # Hand the kernels a tensor already in Julia, so no run pays for
    # translating it. Julia owns this storage outright rather than leasing it
    # from the runtime's pool, so releasing it is a no-op.
    return JuliaOwnedTensor(
        tns.ftype, tns.shape, lambda _: None, tensor_to_jl(tns), False
    )


def benchmark_variant(
    name, kernel, program, graphs, make_args, n, source, optimize="",
    make_executor=GlamExecutor,
):
    """Time the first run and the steady-state runs of a GLAM program."""
    print("-" * 70)
    print(f"{name} GLAM BFS")
    print("-" * 70)

    # Warmup / JIT compilation.
    t0 = time.perf_counter()
    result = ft.to_numpy(kernel(*graphs, n, source=source))
    jit_time = (time.perf_counter() - t0) * 1000.0
    print(f"  First run (parse + JIT + execution): {jit_time:.2f} ms")

    # Steady-state timed runs. The executor is deliberately reused so parsing
    # and lowering setup are not included in the execution measurements.
    executor = make_executor(program, optimize=optimize)
    executor(make_args())
    times = []
    for _ in range(5):
        # Fresh arguments each run, since the program may update its inputs.
        args = make_args()
        t0 = time.perf_counter()
        _ = ft.to_numpy(executor(args))
        times.append((time.perf_counter() - t0) * 1000.0)
    mean = np.mean(times)
    print(
        f"  Execution time (5 runs): {mean:.2f} ms ± {np.std(times):.2f} ms "
        f"(min: {min(times):.2f} ms)\n"
    )
    return result, mean, min(times)


def run_benchmark():
    print("=" * 70)
    print("Benchmarking GLAM BFS on SuiteSparse SNAP/soc-Epinions1")
    print("=" * 70)

    G, G_T, mat_sp, n = load_soc_epinions1()
    print(f"Matrix: SNAP/soc-Epinions1 | Nodes (n): {n} | Non-zeros: {mat_sp.nnz}")
    source = 0

    # Compute reference BFS depths using SciPy.
    print("\nComputing SciPy reference BFS...")
    t0 = time.perf_counter()
    scipy_depths = shortest_path(mat_sp, unweighted=True, indices=source)
    scipy_time = (time.perf_counter() - t0) * 1000.0
    print(f"  SciPy time: {scipy_time:.2f} ms")
    # Shift to GLAM's numbering: depth + 1, and 0 for unreachable nodes.
    scipy_levels = np.where(np.isfinite(scipy_depths), scipy_depths + 1, 0)

    # The loop runs once per level: the last one empties the frontier.
    iters = int(scipy_levels.max())
    print(f"  BFS runs {iters} iterations (source node {source})\n")

    variants = [
        (
            "Push-only",
            bfs_push_only,
            bfs_prgm,
            (G,),
            lambda: {"G": [G], "source": [scalar(source)]},
            "",
            GlamExecutor,
        ),
        (
            "Auto push-pull (optimize='all')",
            bfs_auto_push_pull,
            bfs_prgm,
            (G,),
            lambda: {"G": [G], "source": [scalar(source)]},
            "all",
            GlamExecutor,
        ),
        (
            "Auto push-pull, G_T given (optimize='all')",
            bfs_auto_push_pull_given_transpose,
            bfs_prgm,
            (G, G_T),
            lambda: {"G": [G, (G_T, (1, 0))], "source": [scalar(source)]},
            "all",
            GlamExecutor,
        ),
        (
            "Dumped push-pull module, G_T given",
            bfs_from_julia_module,
            bfs_prgm,
            (G, G_T),
            lambda: {"G": [G, (G_T, (1, 0))], "source": [scalar(source)]},
            "",
            make_julia_executor,
        ),
    ]
    results = []
    for name, kernel, program, graphs, make_args, optimize, make_executor in variants:
        arr_glam, mean_glam, min_glam = benchmark_variant(
            name,
            kernel,
            program,
            graphs,
            make_args,
            n,
            source,
            optimize=optimize,
            make_executor=make_executor,
        )
        matches = np.array_equal(arr_glam, scipy_levels)
        results.append((name, mean_glam, min_glam, matches))

    print("=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"  {'SciPy BFS:':<38} {scipy_time:8.2f} ms")
    for name, mean_glam, min_glam, matches in results:
        print(
            f"  {f'GLAM {name} BFS ({iters} iters):':<38} {mean_glam:8.2f} ms "
            f"(min: {min_glam:.2f} ms)"
        )
        print(f"  {'  Per-iteration average:':<38} {mean_glam / iters:8.3f} ms")
        print(f"  {'  Matches SciPy:':<38} {str(matches):>8}")
    print("=" * 70)


if __name__ == "__main__":
    run_benchmark()
