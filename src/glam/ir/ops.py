"""Ops GLAM adds to those of Finch."""

from typing import Any

import numpy as np
from finch.algebra import FinchOperator, FType, ftype
from finch.algebra.algebra import SingletonOperatorFType


class _SizeFType(SingletonOperatorFType):
    arity = 2

    @property
    def operator(self):
        return size

    def return_type(self, tns: FType, axis: FType) -> FType:  # type: ignore[override]
        return ftype(np.intp)


class _Size(FinchOperator):
    """The extent of an axis of a tensor."""

    @property
    def ftype(self):
        return _SizeFType()

    def __call__(self, tns: Any, axis: int) -> Any:
        return tns.shape[axis]

    def __repr__(self) -> str:
        return "size"


size = _Size()
