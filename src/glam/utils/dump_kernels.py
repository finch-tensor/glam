"""Dump the Julia module GLAM compiles for a program: its Finch kernels and
the driver function which runs them, along with the core GLAM program and
its formats right before it is lowered to assembly.

Usage:
    python -m glam.utils.dump_kernels --algos bfs bellman_ford --optimize all
    python -m glam.utils.dump_kernels --algos bellman_ford --optimize active-set
    python -m glam.utils.dump_kernels --prgm path/to/program.glam
"""

from __future__ import annotations

import argparse
import importlib
import math
import pkgutil
from pathlib import Path
from typing import Any

import numpy as np
from finch.tensor import FiberTensorFType

from glam import algorithms
from glam.compile.julia_lowerer import JuliaLowerer
from glam.executor import OPTIMIZATIONS, GlamExecutor, parse_optimizations
from glam.ir.formats import level_names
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


def write_module(executor: GlamExecutor, path: Path) -> None:
    """Write the Julia module of executor to path, and its core program next
    to it with the suffix .glam."""
    path.parent.mkdir(parents=True, exist_ok=True)
    module_name = f"Glam_{executor.compiled.name.val}"
    released = InsertReleases().run(executor.compiled, PassContext())
    path.write_text(JuliaLowerer()(released, module_name))
    path.with_suffix(".glam").write_text(core_source(executor))


def dump_kernels(
    prgm: str,
    optimize: str = "",
    out_dir: Path | str = DEFAULT_OUT_DIR,
    name: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Compile prgm and write its Julia module to
    out_dir/name/<module>.jl, and its core program to out_dir/name/<module>.glam,
    where module is unoptimized without optimizations, optimized with all of
    them, and else the optimizations applied, joined by +.

    name defaults to the function name of the program. Returns the path the
    module was written to.
    """
    executor = GlamExecutor(prgm, optimize=optimize, metadata=metadata)
    name = name or executor.core_program.name.val
    path = Path(out_dir) / name / f"{module_file_stem(optimize)}.jl"
    write_module(executor, path)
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
        print(f"Dumped the Julia module to {path} and the core program to"
              f" {path.with_suffix('.glam')}")

