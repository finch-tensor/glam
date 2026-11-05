"""Dump the Julia modules of every algorithm GlamBenchmarks runs, under every
combination of optimizations it runs that algorithm with, to
out_dir/<algo>/<combination>/<algo>.jl, clearing out_dir first.

Usage:
    python -m glam.utils.dump_benchmark_kernels
    python -m glam.utils.dump_benchmark_kernels --out-dir path/to/dir
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

from glam.executor import ACTIVE_SET, DELTA_STEP, PUSH_PULL, GlamExecutor
from glam.passes.core_analyze.push_pull_analysis import PUSH_PULL_TRANSPOSES
from glam.passes.core_optimize.active_set import (
    ACTIVE_SET_EQUALITY_MODE,
    ACTIVE_SET_EQUALITY_THRESHOLD,
    RELATIVE_THRESHOLD,
    STRICT,
)
from glam.passes.core_optimize.delta_stepping import DELTA_STEPPING_DELTA
from glam.utils.dump_kernels import DEFAULT_OUT_DIR, algo_prgm, write_module

DELTA = 2.0
PAGERANK_THRESHOLD = 1e-4

BFS_COMBINATIONS = ((), (PUSH_PULL,))
ACTIVE_SET_COMBINATIONS = ((), (ACTIVE_SET,), (ACTIVE_SET, PUSH_PULL))
SSSP_COMBINATIONS = (
    (),
    (ACTIVE_SET,),
    (DELTA_STEP,),
    (DELTA_STEP, ACTIVE_SET),
    (ACTIVE_SET, PUSH_PULL),
    (DELTA_STEP, PUSH_PULL),
    (DELTA_STEP, ACTIVE_SET, PUSH_PULL),
)

# The optimization combinations of each algorithm in GlamBenchmarks'
# results/manifest.md.
BENCHMARK_COMBINATIONS = {
    "bfs": BFS_COMBINATIONS,
    "multi_source_bfs": BFS_COMBINATIONS,
    "bellman_ford": ACTIVE_SET_COMBINATIONS,
    "sssp": SSSP_COMBINATIONS,
    "multi_source_sssp": SSSP_COMBINATIONS,
    "pagerank": ACTIVE_SET_COMBINATIONS,
    "kcore_all": BFS_COMBINATIONS,
}


def combination_dir(combination: tuple[str, ...]) -> str:
    return "+".join(combination) or "noopt"


def benchmark_metadata(algo: str, combination: tuple[str, ...]) -> dict[str, Any]:
    """The metadata the benchmarks compile algo with: G is the only argument
    whose transpose is provided, delta-step buckets have width DELTA, and
    active-set is strict except for pagerank, which uses a relative threshold."""
    metadata: dict[str, Any] = {}
    if PUSH_PULL in combination:
        metadata[PUSH_PULL_TRANSPOSES] = ["G"]
    if DELTA_STEP in combination:
        metadata[DELTA_STEPPING_DELTA] = DELTA
    if ACTIVE_SET in combination and algo == "pagerank":
        metadata[ACTIVE_SET_EQUALITY_MODE] = RELATIVE_THRESHOLD
        metadata[ACTIVE_SET_EQUALITY_THRESHOLD] = PAGERANK_THRESHOLD
    elif ACTIVE_SET in combination:
        metadata[ACTIVE_SET_EQUALITY_MODE] = STRICT
    return metadata


def dump_benchmark_kernels(out_dir: Path) -> None:
    shutil.rmtree(out_dir, ignore_errors=True)
    for algo, combinations in BENCHMARK_COMBINATIONS.items():
        prgm = algo_prgm(algo)
        for combination in combinations:
            executor = GlamExecutor(
                prgm,
                optimize=",".join(combination),
                metadata=benchmark_metadata(algo, combination),
            )
            path = out_dir / algo / combination_dir(combination) / f"{algo}.jl"
            write_module(executor, path)
            print(f"Dumped {algo} to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"directory to dump the modules under (default: {DEFAULT_OUT_DIR})",
    )
    dump_benchmark_kernels(parser.parse_args().out_dir)
