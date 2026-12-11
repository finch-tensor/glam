"""The format of the scalars semiring reductions short-circuit through.

A kernel reducing into a Finch.ShortCircuitScalar may exit its loops early
once the scalar holds an annihilator of the reduction. finch-tensor has no
format for it, so GLAM defines one, and teaches finch-tensor's Julia backend
to build its prototype: the constructor source of finch-tensor is wrapped so
it handles ShortCircuitScalarFType and delegates every other format.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from finch.algebra import AbstractFillFType, FType, TensorFType
from finch.compile_jl import compiler as jl_compiler
from finch.compile_jl import types as jl_types
from finch.compile_jl.types import _julia_literal, _leaf_type_str

# finch-tensor's constructor source, before GLAM wraps it.
_FINCH_CONSTRUCTOR_STR = jl_types.ftype_to_jl_constructor_str


@dataclass(frozen=True)
class ShortCircuitScalarFType(TensorFType):
    """The format of a scalar holding its fill which a kernel reduces into,
    passed to Julia as a Finch.ShortCircuitScalar."""

    _fill_type: AbstractFillFType
    _element_type: FType

    @property
    def fill_type(self) -> AbstractFillFType:
        return self._fill_type

    def with_fill(self, fill_type: AbstractFillFType) -> ShortCircuitScalarFType:
        return replace(self, _fill_type=fill_type)

    @property
    def element_type(self) -> FType:
        return self._element_type

    @property
    def shape_type(self) -> tuple:
        return ()

    @property
    def level_format_properties(self) -> list:
        return []

    def from_numpy(self, arr):
        raise NotImplementedError("A short-circuit scalar lives only in Julia")

    def construct(self, shape: tuple):
        raise NotImplementedError("A short-circuit scalar lives only in Julia")

    def __call__(self, val: Any):
        raise NotImplementedError("A short-circuit scalar lives only in Julia")


def short_circuit_scalar_type_str(ftype: ShortCircuitScalarFType) -> str:
    """The Julia type of a short-circuit scalar of ftype."""
    return (
        f"Finch.ShortCircuitScalar{{{_julia_literal(ftype.fill_type)}, "
        f"{_leaf_type_str(ftype.element_type)}}}"
    )


def ftype_to_jl_constructor_str(ftype: FType) -> str:
    """Julia source constructing a minimal instance of ftype, as
    finch-tensor's, which also constructs short-circuit scalars."""
    if isinstance(ftype, ShortCircuitScalarFType):
        return f"{short_circuit_scalar_type_str(ftype)}()"
    return _FINCH_CONSTRUCTOR_STR(ftype)


# The modules of finch-tensor which look the constructor source up as a global.
jl_types.ftype_to_jl_constructor_str = ftype_to_jl_constructor_str
jl_compiler.ftype_to_jl_constructor_str = ftype_to_jl_constructor_str
