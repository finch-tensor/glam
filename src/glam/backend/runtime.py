"""The Julia runtime used by the GLAM backend."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

from finch.compile_jl import DefaultFinchJLRuntime
from finch.compile_jl.julia import jl

JL_RUNTIME = DefaultFinchJLRuntime()

# The Julia kernels run outside of Finch kernels.
JULIA_KERNELS_DIR = Path(__file__).with_name("kernels")
TRANSPOSE_KERNELS = JULIA_KERNELS_DIR / "transpose.jl"
OUT_DEGREE_KERNELS = JULIA_KERNELS_DIR / "out_degree.jl"
STORED_KERNELS = JULIA_KERNELS_DIR / "stored.jl"
DIAGONAL_KERNELS = JULIA_KERNELS_DIR / "diagonal.jl"
BUFFER_KERNELS = JULIA_KERNELS_DIR / "buffers.jl"
CUSTOM_KERNEL_FILES = (
    TRANSPOSE_KERNELS,
    OUT_DEGREE_KERNELS,
    STORED_KERNELS,
    DIAGONAL_KERNELS,
)
JULIA_KERNELS = (*CUSTOM_KERNEL_FILES, BUFFER_KERNELS)


@cache
def _custom_kernels() -> Any:
    """The module the custom kernels are loaded into, loaded once."""
    for path in CUSTOM_KERNEL_FILES:
        jl.include(str(path))
    return jl


def call_custom_kernel(name: str, *args: Any) -> Any:
    """The result of the custom kernel name called on the Julia tensors args."""
    return _custom_kernels().seval(name)(*args)
