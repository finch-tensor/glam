"""The Julia runtime used by the GLAM backend."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

from finch.compile_jl import DefaultFinchJLRuntime
from finch.compile_jl.julia import jl

JL_RUNTIME = DefaultFinchJLRuntime()

# The Julia kernels run outside of Finch kernels.
JULIA_KERNELS = Path(__file__).with_name("julia_kernels.jl")


@cache
def _julia_kernels() -> Any:
    """The module the Julia kernels are loaded into, loaded once."""
    jl.include(str(JULIA_KERNELS))
    return jl


def transpose(tns: Any) -> Any:
    """The transpose of the Julia Dense(SparseList) matrix tns."""
    return _julia_kernels().glam_transpose(tns)
