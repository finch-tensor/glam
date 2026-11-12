"""The Julia runtime used by the GLAM backend."""

from __future__ import annotations

from functools import cache
from pathlib import Path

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
JULIA_KERNELS = (
    BUFFER_KERNELS,
    OPERATOR_KERNELS,
    TRANSPOSE_KERNELS,
    DIMENSION_SIZE_KERNELS,
    DIAGONAL_KERNELS,
    ARANGE_KERNELS,
    OUTDEGREE_KERNELS,
    NNZ_KERNELS,
)


@cache
def load_julia_kernels() -> None:
    """Load the Julia kernels into Main, once, before any Finch kernel which
    calls the operators they define is compiled there."""
    for path in JULIA_KERNELS:
        jl.include(str(path))
