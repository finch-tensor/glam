"""Dump the Julia modules of every glam program GlamBenchmarks runs, under every
optimize string it compiles that program with, to
<algo>/<combination>/<algo>.jl next to this script, with the core program
before assembly lowering, and its formats, next to each in <algo>.glam.

The variants mirror GlamBenchmarks' src/glam_kernels.py. Its delta-step
variants are compiled once per graph delta; here they use DELTA, its delta for
the unweighted graphs.

Usage:
    poetry run python compiled_kernels/dump_benchmark_kernels.py
    poetry run python compiled_kernels/dump_benchmark_kernels.py --algos sssp
    poetry run python compiled_kernels/dump_benchmark_kernels.py \
        --algos sssp bfs --variants noopt delta-step+active-set

Without --variants, each algorithm dumped has its directory cleared first, so
no module of a variant it no longer runs is left behind.
"""

from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from finch.tensor import FiberTensorFType

from glam.algorithms.betweenness import betweenness_prgm
from glam.algorithms.bfs import bfs_prgm
from glam.algorithms.multi_source_bfs import multi_source_bfs_prgm
from glam.algorithms.multi_source_sssp import multi_source_sssp_prgm
from glam.algorithms.sssp import sssp_prgm
from glam.executor import ACTIVE_SET, DELTA_STEP, PUSH_PULL, GlamExecutor
from glam.ir.formats import level_names
from glam.passes.core_analyze.push_pull_analysis import PUSH_PULL_TRANSPOSES
from glam.passes.core_optimize.delta_stepping import DELTA_STEPPING_DELTA

OUT_DIR = Path(__file__).resolve().parent
DELTA = 2.0

# push-pull only reads G, whose transpose the benchmarks provide, through a
# transpose.
G_TRANSPOSED = {PUSH_PULL_TRANSPOSES: ["G"]}

BFS_VARIANTS = (((), None), ((PUSH_PULL,), G_TRANSPOSED))
SSSP_VARIANTS = (
    ((), None),
    ((ACTIVE_SET,), None),
    ((DELTA_STEP,), None),
    ((DELTA_STEP, ACTIVE_SET), None),
)

# Each algorithm, its program, and the (optimizations, metadata) of each
# variant GlamBenchmarks compiles it with.
BENCHMARK_VARIANTS = {
    "bfs": (bfs_prgm, BFS_VARIANTS),
    "multi_source_bfs": (multi_source_bfs_prgm, BFS_VARIANTS),
    "sssp": (sssp_prgm, SSSP_VARIANTS),
    "multi_source_sssp": (multi_source_sssp_prgm, SSSP_VARIANTS),
    "betweenness": (betweenness_prgm, (((), None), ((PUSH_PULL,), G_TRANSPOSED))),
}


def fill_literal(fill: Any) -> str:
    """fill as a GLAM literal."""
    if isinstance(fill, (bool, np.bool_)):
        return "true" if fill else "false"
    if isinstance(fill, (float, np.floating)) and math.isinf(fill):
        return "Inf" if fill > 0 else "-Inf"
    return str(fill)


def format_declaration(fmt: FiberTensorFType) -> str:
    """fmt the way a GLAM program declares it."""
    fill = fill_literal(fmt.fill_value.value)
    if fmt.ndim == 0:
        return f"Scalar({fill})"
    declaration = f"Element({fill})"
    for level in reversed(level_names(fmt)):
        declaration = f"{level}({declaration})"
    return f"Tensor({declaration})"


def core_source(executor: GlamExecutor) -> str:
    """The core program of executor, followed by the formats of its tensors."""
    formats = executor.context.formats
    declarations = sorted(
        f"{alias.name}: {format_declaration(fmt)}" for alias, fmt in formats.items()
    )
    return "\n".join([str(executor.core_program), "", *declarations, ""])


def variant_metadata(
    combination: tuple[str, ...], metadata: dict[str, Any] | None
) -> dict[str, Any]:
    """metadata, with the bucket width DELTA if combination delta-steps."""
    metadata = dict(metadata or {})
    if DELTA_STEP in combination:
        metadata[DELTA_STEPPING_DELTA] = DELTA
    return metadata


def variant_name(combination: tuple[str, ...]) -> str:
    """The directory of the variant applying combination."""
    return "+".join(combination) or "noopt"


def dump_benchmark_kernels(
    algos: list[str] | None = None, variants: list[str] | None = None
) -> None:
    """Dump the variants named variants, or all, of algos, or all."""
    for algo in algos or BENCHMARK_VARIANTS:
        prgm, algo_variants = BENCHMARK_VARIANTS[algo]
        if variants is None:
            shutil.rmtree(OUT_DIR / algo, ignore_errors=True)
        for combination, metadata in algo_variants:
            variant = variant_name(combination)
            if variants is not None and variant not in variants:
                continue
            executor = GlamExecutor(
                prgm,
                optimize=",".join(combination),
                metadata=variant_metadata(combination, metadata),
            )
            path = executor.dump_kernels(OUT_DIR / algo / variant / f"{algo}.jl")
            path.with_suffix(".glam").write_text(core_source(executor))
            print(f"Dumped {algo} to {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--algos",
        nargs="+",
        choices=list(BENCHMARK_VARIANTS),
        help="algorithms to dump (default: all)",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        help="variants to dump, such as noopt or delta-step+active-set"
        " (default: all)",
    )
    args = parser.parse_args()
    algos = args.algos or list(BENCHMARK_VARIANTS)
    known = {
        variant_name(combination)
        for algo in algos
        for combination, _ in BENCHMARK_VARIANTS[algo][1]
    }
    unknown = sorted(set(args.variants or ()) - known)
    if unknown:
        parser.error(
            f"unknown variants {unknown} of {', '.join(algos)};"
            f" expected any of {sorted(known)}"
        )
    return args


if __name__ == "__main__":
    args = parse_args()
    dump_benchmark_kernels(args.algos, args.variants)
