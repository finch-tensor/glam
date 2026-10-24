"""Dump the Julia module GLAM compiles for a program: its Finch kernels and
the driver function which runs them.

Usage:
    python -m glam.utils.dump_kernels --algos bfs bellman_ford --optimize all
    python -m glam.utils.dump_kernels --algos bellman_ford --optimize active-set
    python -m glam.utils.dump_kernels --prgm path/to/program.glam
"""

from __future__ import annotations

import argparse
import importlib
import pkgutil
from pathlib import Path

from glam import algorithms
from glam.compile.julia_lowerer import JuliaLowerer
from glam.executor import OPTIMIZATIONS, GlamExecutor, parse_optimizations
from glam.passes.assembly_optimize.insert_releases import InsertReleases
from glam.passes.passes import PassContext

DEFAULT_OUT_DIR = Path("compiled_kernels")


def available_algos() -> list[str]:
    """Names of the modules in glam.algorithms."""
    return sorted(module.name for module in pkgutil.iter_modules(algorithms.__path__))


def algo_prgm(name: str) -> str:
    """The program string <name>_prgm of the module glam.algorithms.<name>."""
    module = importlib.import_module(f"glam.algorithms.{name}")
    return getattr(module, f"{name}_prgm")


def module_file_stem(optimize: str) -> str:
    optimizations = parse_optimizations(optimize)
    if not optimizations:
        return "unoptimized"
    if optimizations == frozenset(OPTIMIZATIONS):
        return "optimized"
    return "+".join(sorted(optimizations))


def dump_kernels(
    prgm: str,
    optimize: str = "",
    out_dir: Path | str = DEFAULT_OUT_DIR,
    name: str | None = None,
) -> Path:
    """Compile prgm and write its Julia module to
    out_dir/name/<module>.jl, where module is unoptimized without
    optimizations, optimized with all of them, and else the optimizations
    applied, joined by +.

    name defaults to the function name of the program. Returns the path the
    module was written to.
    """
    executor = GlamExecutor(prgm, optimize=optimize)
    name = name or executor.core_program.name.val
    path = Path(out_dir) / name / f"{module_file_stem(optimize)}.jl"
    path.parent.mkdir(parents=True, exist_ok=True)
    module_name = f"Glam_{executor.compiled.name.val}"
    released = InsertReleases().run(executor.compiled, PassContext())
    path.write_text(JuliaLowerer()(released, module_name))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--algos",
        nargs="+",
        default=[],
        choices=available_algos(),
        help="algorithms from glam.algorithms to compile",
    )
    parser.add_argument(
        "--prgm",
        type=Path,
        help="file holding a GLAM program to compile",
    )
    parser.add_argument(
        "--optimize",
        default="",
        help="comma separated optimizations to apply: all, or any of "
        f"{', '.join(OPTIMIZATIONS)} (default: none)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"directory to dump the modules under (default: {DEFAULT_OUT_DIR})",
    )
    args = parser.parse_args()
    if not args.algos and args.prgm is None:
        parser.error("pass --algos and/or --prgm")

    programs = [(algo, algo_prgm(algo)) for algo in args.algos]
    if args.prgm is not None:
        programs.append((None, args.prgm.read_text()))
    for name, prgm in programs:
        path = dump_kernels(prgm, args.optimize, args.out_dir, name)
        print(f"Dumped the Julia module to {path}")

