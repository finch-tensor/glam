import argparse
import time
from pathlib import Path
import numpy as np
import scipy.io as sio
from scipy.sparse.csgraph import shortest_path

import finch as ft
from finch.compile_jl.interop import tensor_to_jl
from finch.compile_jl.julia import jl
from finch.compile_jl.runtime import JuliaOwnedTensor
from glam.executor import GlamExecutor
from glam.ir.assembly_nodes import kernels


# Level-synchronous BFS. level[i] is 1 + the BFS depth of node i, or 0 if i
# is unreachable. GLAM has no choose reduction, so the frontier update uses
# or, which matches choose(false) on booleans. Summing booleans infers a
# boolean result, so the frontier is scaled by 1 to count it as integers.
BFS_PUSH_ONLY = """
function bfs(G, n, source)
    visited[i] = full(n[], False)
    frontier[i] = full(n[], False)
    frontier[i] = where(equal(arange(n[]), source[]), True, frontier[i])
    level[i] = full(n[], 0)
    level_idx[] = 1
    fnz_count[] = 1
    while fnz_count[] > 0
        level[i] = level[i] | (frontier[i] * level_idx[])
        visited[i] = visited[i] or frontier[i]
        frontier[j] or= frontier[i] and G[i, j] and not visited[j]
        fnz_count[] += frontier[i] * 1
        level_idx[] = level_idx[] + 1
    end
    return level
end
"""

BFS_MANUAL_PUSH_PULL = """
function bfs(G, G_T, frontier, n)
    visited[i] = full(n[], False)
    level[i] = full(n[], 0)
    level_idx[] = 1
    fnz_count[] = 1
    while fnz_count[] > 0
        level[i] = level[i] | (frontier[i] * level_idx[])
        visited[i] = visited[i] or frontier[i]
        if fnz_count[] / n[] > 0.01
            frontier[j] or= frontier[i] and G_T[j, i] and not visited[j]
        else
            frontier[j] or= frontier[i] and G[i, j] and not visited[j]
        end
        fnz_count[] += frontier[i] * 1
        level_idx[] = level_idx[] + 1
    end
    return level
end
"""


def bfs_push_only(G, n, source=0):
    """Run the parsed GLAM push-only BFS program."""
    executor = GlamExecutor(BFS_PUSH_ONLY, optimize=False)
    return executor(G, ft.Scalar(n), ft.ConstantScalar(source))


def bfs_manual_push_pull(G, G_T, n, source=0):
    """Run the parsed GLAM manual push-pull BFS program."""
    executor = GlamExecutor(BFS_MANUAL_PUSH_PULL, optimize=False)
    return executor(G, G_T, sparse_frontier(n, source), ft.Scalar(n))


def sparse_frontier(n, source):
    """A SparseByteMap boolean vector of length n holding only source."""
    val = np.zeros(n, dtype=np.bool_)
    val[source] = True
    elem = ft.element(np.False_, ft.ftype(np.bool_), ft.ftype(np.intp))
    lvl = ft.SparseByteMapLevel(
        ft.ElementLevel(elem, ft.NumpyBuffer(val)),
        np.intp(n),
        ft.NumpyBuffer(np.array([0, 1], dtype=np.intp)),
        ft.NumpyBuffer(val.copy()),
        ft.NumpyBuffer(np.array([source], dtype=np.intp)),
    )
    return ft.FiberTensor(lvl)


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


def dump_kernels(executor, out_dir):
    """Write the Finch Julia kernel of every kernel block the executor compiled."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for c, compiled in enumerate(executor.compiled_cache.values()):
        for k, block in enumerate(kernels(compiled)):
            arguments = ", ".join(
                f"{alias} :: {ftype}" for alias, ftype in block.arguments.items()
            )
            produced = ", ".join(str(alias) for alias in block.produced)
            header = (
                f"# compiled program {c}, block kernel {k}\n"
                f"# arguments: {arguments}\n"
                f"# produces: {produced}\n\n"
            )
            path = out_dir / f"program{c}_block{k:02d}.jl"
            path.write_text(header + block.kernel.jl_code)
    print(f"  Dumped Finch Julia kernels to {out_dir}")


def benchmark_variant(
    name, kernel, program, graphs, make_args, n, source, kernel_dump_dir=None,
    optimize=False,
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
    executor = GlamExecutor(program, optimize=optimize)
    executor(*make_args())
    if kernel_dump_dir is not None:
        dump_kernels(executor, kernel_dump_dir)
    times = []
    for _ in range(5):
        # Fresh arguments each run, since the program may update its inputs.
        args = make_args()
        t0 = time.perf_counter()
        _ = ft.to_numpy(executor(*args))
        times.append((time.perf_counter() - t0) * 1000.0)
    mean = np.mean(times)
    print(
        f"  Execution time (5 runs): {mean:.2f} ms ± {np.std(times):.2f} ms "
        f"(min: {min(times):.2f} ms)\n"
    )
    return result, mean, min(times)


def benchmark_julia_driver(G, G_T, n, source):
    """Time glam_driver.jl, which runs the push-pull kernels from Julia."""
    print("-" * 70)
    print("Manual push-pull GLAM BFS, Julia driver")
    print("-" * 70)
    jl.include(str(Path(__file__).parent / "glam_driver.jl"))
    G, G_T = G.raw_julia_obj, G_T.raw_julia_obj

    def run():
        # The driver overwrites its frontier, so each run gets a fresh one.
        frontier = tensor_to_jl(sparse_frontier(n, source))
        t0 = time.perf_counter()
        level = jl.bfs_driver(G, G_T, frontier, n)
        return level, (time.perf_counter() - t0) * 1000.0

    level, jit_time = run()
    print(f"  First run (JIT + execution): {jit_time:.2f} ms")
    result = np.asarray(jl.Array(level))
    times = [run()[1] for _ in range(5)]
    mean = np.mean(times)
    print(
        f"  Execution time (5 runs): {mean:.2f} ms ± {np.std(times):.2f} ms "
        f"(min: {min(times):.2f} ms)\n"
    )
    return result, mean, min(times)


def run_benchmark(kernel_dump_dir=None):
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
            "push_only",
            bfs_push_only,
            BFS_PUSH_ONLY,
            (G,),
            lambda: (G, ft.Scalar(n), ft.ConstantScalar(source)),
        ),
        (
            "Manual push-pull",
            "manual_push_pull",
            bfs_manual_push_pull,
            BFS_MANUAL_PUSH_PULL,
            (G, G_T),
            lambda: (G, G_T, sparse_frontier(n, source), ft.Scalar(n)),
        ),
    ]
    results = []
    for name, dir_name, kernel, program, graphs, make_args in variants:
        dump_dir = None
        if kernel_dump_dir is not None:
            dump_dir = Path(kernel_dump_dir) / dir_name
        arr_glam, mean_glam, min_glam = benchmark_variant(
            name,
            kernel,
            program,
            graphs,
            make_args,
            n,
            source,
            kernel_dump_dir=dump_dir,
            optimize=False,
        )
        matches = np.array_equal(arr_glam, scipy_levels)
        results.append((name, mean_glam, min_glam, matches))

    arr_jl, mean_jl, min_jl = benchmark_julia_driver(G, G_T, n, source)
    matches = np.array_equal(arr_jl, scipy_levels)
    results.append(("Julia-driven push-pull", mean_jl, min_jl, matches))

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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dump-kernels",
        nargs="?",
        const=str(Path(__file__).parent / "kernels"),
        default=None,
        metavar="DIR",
        help="write the Finch Julia kernels of each BFS program under DIR",
    )
    run_benchmark(kernel_dump_dir=parser.parse_args().dump_kernels)
