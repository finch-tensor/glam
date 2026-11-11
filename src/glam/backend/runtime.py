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
DIMENSION_SIZE_KERNELS = JULIA_KERNELS_DIR / "dimension_size.jl"
DIAGONAL_KERNELS = JULIA_KERNELS_DIR / "diagonal.jl"
ARANGE_KERNELS = JULIA_KERNELS_DIR / "arange.jl"
OUTDEGREE_KERNELS = JULIA_KERNELS_DIR / "outdegree.jl"
NNZ_KERNELS = JULIA_KERNELS_DIR / "nnz.jl"
BUFFER_KERNELS = JULIA_KERNELS_DIR / "buffers.jl"
# Operators Finch kernels call, such as xorshift64.
OPERATOR_KERNELS = JULIA_KERNELS_DIR / "random.jl"
CUSTOM_KERNEL_FILES = (
    TRANSPOSE_KERNELS,
    DIMENSION_SIZE_KERNELS,
    DIAGONAL_KERNELS,
    ARANGE_KERNELS,
    OUTDEGREE_KERNELS,
    NNZ_KERNELS,
)
JULIA_KERNELS = (BUFFER_KERNELS, OPERATOR_KERNELS, *CUSTOM_KERNEL_FILES)


@cache
def _custom_kernels() -> Any:
    """The module the custom kernels are loaded into, loaded once. Finch
    kernels are compiled in it too, so they can call the operators it
    defines."""
    for path in JULIA_KERNELS:
        jl.include(str(path))
    return jl


def load_julia_kernels() -> None:
    """Load the Julia kernels, once, before any Finch kernel calls them."""
    _custom_kernels()


def call_custom_kernel(name: str, *args: Any) -> Any:
    """The result of the custom kernel name called on the Julia tensors args."""
    return _custom_kernels().seval(name)(*args)
