"""Operators GLAM adds to those of finch-tensor."""

from __future__ import annotations

from typing import Any

import numpy as np
from finch.algebra import FinchOperator, FType, ftype
from finch.algebra.algebra import SingletonOperatorFType


class _ArgMinFType(SingletonOperatorFType):
    @property
    def operator(self):
        return argmin

    arity = 2

    def return_type(self, *args: FType) -> FType:
        return ftype(np.intp(0))

    def init_value(self, type_: FType) -> Any:
        # The init pairs the identity of min for the values with the fill of
        # the tensor written, so the notation lowerer builds it.
        return None


class _ArgMin(FinchOperator):
    """P[j] argmin= E writes the reduced index at which E is least. Ties
    take the first index, and entries where no value is less than the
    identity of min keep the fill of P. It has no pointwise form, and is
    lowered to a minby reduction of (value, index) tuples."""

    def __call__(self, *args: Any) -> Any:
        raise NotImplementedError("argmin is only a reduction")

    def __repr__(self) -> str:
        return "argmin"

    @property
    def ftype(self):
        return _ArgMinFType()


argmin = _ArgMin()
