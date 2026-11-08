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
OUTDEGREE_KERNELS = JULIA_KERNELS_DIR / "outdegree.jl"
NNZ_KERNELS = JULIA_KERNELS_DIR / "nnz.jl"
BUFFER_KERNELS = JULIA_KERNELS_DIR / "buffers.jl"
CUSTOM_KERNEL_FILES = (
    TRANSPOSE_KERNELS,
    DIMENSION_SIZE_KERNELS,
    DIAGONAL_KERNELS,
    OUTDEGREE_KERNELS,
    NNZ_KERNELS,
)
JULIA_KERNELS = (BUFFER_KERNELS, *CUSTOM_KERNEL_FILES)


@cache
def _custom_kernels() -> Any:
    """The module the custom kernels are loaded into, loaded once."""
    for path in JULIA_KERNELS:
        jl.include(str(path))
    return jl


def call_custom_kernel(name: str, *args: Any) -> Any:
    """The result of the custom kernel name called on the Julia tensors args."""
    return _custom_kernels().seval(name)(*args)
