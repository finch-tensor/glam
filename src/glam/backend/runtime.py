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
BUFFER_KERNELS = JULIA_KERNELS_DIR / "buffers.jl"
JULIA_KERNELS = (TRANSPOSE_KERNELS, BUFFER_KERNELS)


@cache
def _transpose_kernels() -> Any:
    """The module the transpose kernels are loaded into, loaded once."""
    jl.include(str(TRANSPOSE_KERNELS))
    return jl


def transpose(tns: Any) -> Any:
    """The transpose of the Julia Dense(SparseList) matrix tns."""
    return _transpose_kernels().glam_transpose(tns)
