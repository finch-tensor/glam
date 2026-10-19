"""Dump the Finch Julia kernels GLAM compiles for a program.

Usage:
    python -m glam.utils.dump_kernels --algos bfs bellman_ford --optimize
    python -m glam.utils.dump_kernels --prgm path/to/program.glam
"""

from __future__ import annotations

import argparse
import importlib
import pkgutil
from pathlib import Path

from glam import algorithms
from glam.executor import GlamExecutor
from glam.ir.assembly_nodes import kernels

DEFAULT_OUT_DIR = Path("compiled_kernels")


def available_algos() -> list[str]:
    """Names of the modules in glam.algorithms."""
    return sorted(module.name for module in pkgutil.iter_modules(algorithms.__path__))


def algo_prgm(name: str) -> str:
    """The program string <name>_prgm of the module glam.algorithms.<name>."""
    module = importlib.import_module(f"glam.algorithms.{name}")
    return getattr(module, f"{name}_prgm")


def dump_kernels(
    prgm: str,
    optimize: bool = False,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    name: str | None = None,
) -> Path:
    """Compile prgm and write each kernel block to out_dir/name/(un)optimized.

    name defaults to the function name of the program. Returns the directory
    the kernels were written to.
    """
    executor = GlamExecutor(prgm, optimize=optimize)
    name = name or executor.core_program.name.val
    kernel_dir = Path(out_dir) / name / ("optimized" if optimize else "unoptimized")
    kernel_dir.mkdir(parents=True, exist_ok=True)
    for path in kernel_dir.glob("block*.jl"):
        path.unlink()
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
        (kernel_dir / f"block{k:02d}.jl").write_text(header + block.kernel.jl_code)
    return kernel_dir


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
        action=argparse.BooleanOptionalAction,
        default=False,
        help="compile with CORE_STATIC_WITH_OPT_PIPELINE",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"directory to dump the kernels under (default: {DEFAULT_OUT_DIR})",
    )
    args = parser.parse_args()
    if not args.algos and args.prgm is None:
        parser.error("pass --algos and/or --prgm")

    programs = [(algo, algo_prgm(algo)) for algo in args.algos]
    if args.prgm is not None:
        programs.append((None, args.prgm.read_text()))
    for name, prgm in programs:
        kernel_dir = dump_kernels(prgm, args.optimize, args.out_dir, name)
        print(f"Dumped kernels to {kernel_dir}")

