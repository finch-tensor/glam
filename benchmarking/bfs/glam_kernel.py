import argparse
import time
from pathlib import Path
import numpy as np
import scipy.io as sio
from scipy.sparse.csgraph import shortest_path

import finch as ft
from finch.compile_jl.interop import tensor_to_jl
from finch.compile_jl.runtime import JuliaOwnedTensor
from glam.executor import GlamExecutor
from glam.ir.assembly_nodes import kernels
from glam.ir.formats import scalar


# Level-synchronous BFS. level[i] is 1 + the BFS depth of node i, or 0 if i
# is unreachable. GLAM has no choose reduction, so the frontier update uses
# or, which matches choose(false) on booleans. fnz_count is an integer scalar,
# so summing the bool frontier into it counts its nonzeros.
BFS_PUSH_ONLY = """
function bfs(G, source)
    visited = Tensor(size(G, 0))
    frontier = Tensor(size(G, 0))
    frontier[source[]] = true
    level = Tensor(size(G, 0))
    level_idx[] = 1
    fnz_count[] = 1
    while fnz_count[] > 0
        level[i] = level[i] | (frontier[i] * level_idx[])
        visited[i] = visited[i] or frontier[i]
        frontier[j] or= frontier[i] and G[i, j] and not visited[j]
        fnz_count[] += frontier[i]
        level_idx[] = level_idx[] + 1
    end
    return level
end

G: Tensor(Dense(SparseList(Element(false))))
visited: Tensor(Dense(Element(false)))
frontier: Tensor(Dense(Element(false)))
level: Tensor(Dense(Element(0)))
source: Scalar(0)
level_idx: Scalar(0)
fnz_count: Scalar(0)
"""

BFS_MANUAL_PUSH_PULL = """
function bfs(G, source, n)
    G_T = Tensor(size(G, 1), size(G, 0))
    G_T[i, j] = G[j, i]
    visited = Tensor(size(G, 0))
    frontier = Tensor(size(G, 0))
    frontier[source[]] = true
    level = Tensor(size(G, 0))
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
        fnz_count[] += frontier[i]
        level_idx[] = level_idx[] + 1
    end
    return level
end

G: Tensor(Dense(SparseList(Element(false))))
G_T: Tensor(Dense(SparseList(Element(false))))
frontier: Tensor(SparseByteMap(Element(false)))
visited: Tensor(Dense(Element(false)))
level: Tensor(Dense(Element(0)))
source: Scalar(0)
n: Scalar(0)
level_idx: Scalar(0)
fnz_count: Scalar(0)
"""


BFS_MANUAL_PUSH_PULL_WITH_TRANSPOSE_INPUT = """
function bfs(G, G_T, source, n)
    not_visited = Tensor(size(G, 0))
    frontier = Tensor(size(G, 0))
    frontier[source[]] = true
    level = Tensor(size(G, 0))
    level_idx[] = 1
    fnz_count[] = 1
    not_visited_count[] = n[]
    while fnz_count[] > 0
        level[i] = level[i] | (frontier[i] * level_idx[])
        not_visited[i] = not_visited[i] and not frontier[i]
        not_visited_count[] = not_visited_count[] - fnz_count[]
        if fnz_count[] > not_visited_count[] or fnz_count[]/n[] > 0.1
            frontier[j] or= frontier[i] and G_T[j, i] and not_visited[j]
        else
            frontier[j] or= frontier[i] and G[i, j] and not_visited[j]
        end
        fnz_count[] += frontier[i]
        level_idx[] = level_idx[] + 1
    end
    return level
end

G: Tensor(Dense(SparseList(Element(false))))
G_T: Tensor(Dense(SparseList(Element(false))))
frontier: Tensor(SparseByteMap(Element(false)))
not_visited: Tensor(Dense(Element(true)))
level: Tensor(Dense(Element(0)))
source: Scalar(0)
n: Scalar(0)
level_idx: Scalar(0)
fnz_count: Scalar(0)
not_visited_count: Scalar(0)
"""


# What InsertPushPullTraversal makes of BFS_PUSH_ONLY, with the compiler's
# aliases renamed. The pull variant reads a transpose of G, which
# LoopInvariantCodeMotion moves out of the loop. Pull runs when the frontier is
# denser than 0.1, or else the variant with fewer nonzeros at its outermost
# index runs.
BFS_AUTO_PUSH_PULL = """
function bfs(G, source)
    G_T = Tensor(size(G, 1), size(G, 0))
    G_T[j, i] = G[i, j]
    visited = Tensor(size(G, 0))
    frontier = Tensor(size(G, 0))
    frontier[source[]] = true
    level = Tensor(size(G, 0))
    level_idx[] = 1
    fnz_count[] = 1
    while fnz_count[] > 0
        level[i] = level[i] | (frontier[i] * level_idx[])
        visited[i] = visited[i] or frontier[i]
        nnz_not_visited[] += where(not visited[j] != false, 1, 0)
        nnz_frontier[] += where(frontier[i] != false, 1, 0)
        frontier_size[] = size(frontier, 0)
        if nnz_frontier[] / frontier_size[] > 0.1 or nnz_not_visited[] < nnz_frontier[]
            frontier[j] or= frontier[i] and G_T[j, i] and not visited[j]
        else
            frontier[j] or= frontier[i] and G[i, j] and not visited[j]
        end
        fnz_count[] += frontier[i]
        level_idx[] = level_idx[] + 1
    end
    return level
end

G: Tensor(Dense(SparseList(Element(false))))
G_T: Tensor(Dense(SparseList(Element(false))))
visited: Tensor(Dense(Element(false)))
frontier: Tensor(Dense(Element(false)))
level: Tensor(Dense(Element(0)))
source: Scalar(0)
level_idx: Scalar(0)
fnz_count: Scalar(0)
nnz_not_visited: Scalar(0)
nnz_frontier: Scalar(0)
frontier_size: Scalar(0)
"""


def bfs_push_only(G, n, source=0):
    """Run the parsed GLAM push-only BFS program."""
    executor = GlamExecutor(BFS_PUSH_ONLY, optimize=False)
    return executor(G, scalar(source))


def bfs_auto_push_pull(G, n, source=0):
    """Run the push-only program with InsertPushPullTraversal."""
    executor = GlamExecutor(BFS_PUSH_ONLY, optimize=True)
    return executor(G, scalar(source))


def bfs_auto_push_pull_transformed(G, n, source=0):
    """Run the program InsertPushPullTraversal makes of the push-only one."""
    executor = GlamExecutor(BFS_AUTO_PUSH_PULL, optimize=False)
    return executor(G, scalar(source))


def bfs_manual_push_pull(G, n, source=0):
    """Run the parsed GLAM manual push-pull BFS program."""
    executor = GlamExecutor(BFS_MANUAL_PUSH_PULL, optimize=False)
    return executor(G, scalar(source), scalar(n))


def bfs_manual_push_pull_with_transpose_input(G, G_T, n, source=0):
    """Run the parsed GLAM manual push-pull BFS program with G_T as an input."""
    executor = GlamExecutor(BFS_MANUAL_PUSH_PULL_WITH_TRANSPOSE_INPUT, optimize=False)
    return executor(G, G_T, scalar(source), scalar(n))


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
    for k, block in enumerate(kernels(executor.compiled)):
        arguments = ", ".join(
            f"{alias} :: {ftype}" for alias, ftype in block.arguments.items()
        )
        produced = ", ".join(str(alias) for alias in block.produced)
        header = (
            f"# block kernel {k}\n"
            f"# arguments: {arguments}\n"
            f"# produces: {produced}\n\n"
        )
        path = out_dir / f"block{k:02d}.jl"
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
            lambda: (G, scalar(source)),
            False,
        ),
        (
            "Auto push-pull (optimize=True)",
            "auto_push_pull",
            bfs_auto_push_pull,
            BFS_PUSH_ONLY,
            (G,),
            lambda: (G, scalar(source)),
            True,
        ),
        (
            "Auto push-pull (transformed program)",
            "auto_push_pull_transformed",
            bfs_auto_push_pull_transformed,
            BFS_AUTO_PUSH_PULL,
            (G,),
            lambda: (G, scalar(source)),
            False,
        ),
        (
            "Manual push-pull",
            "manual_push_pull",
            bfs_manual_push_pull,
            BFS_MANUAL_PUSH_PULL,
            (G,),
            lambda: (G, scalar(source), scalar(n)),
            False,
        ),
        (
            "Manual push-pull with transpose input",
            "manual_push_pull_with_transpose_input",
            bfs_manual_push_pull_with_transpose_input,
            BFS_MANUAL_PUSH_PULL_WITH_TRANSPOSE_INPUT,
            (G, G_T),
            lambda: (G, G_T, scalar(source), scalar(n)),
            False,
        ),
    ]
    results = []
    for name, dir_name, kernel, program, graphs, make_args, optimize in variants:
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
            optimize=optimize,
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
