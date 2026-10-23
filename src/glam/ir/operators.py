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
        # The init is the identity of min for the type of the values, which
        # the notation lowerer finds.
        return None


class _ArgMin(FinchOperator):
    """P[j] argmin= E writes the reduced index at which E is least. Ties
    take the last index, and entries where no value is less than the
    identity of min keep the fill of P. It has no pointwise form, and is
    lowered to a min reduction, then a write of each index reaching it."""

    def __call__(self, *args: Any) -> Any:
        raise NotImplementedError("argmin is only a reduction")

    def __repr__(self) -> str:
        return "argmin"

    @property
    def ftype(self):
        return _ArgMinFType()


argmin = _ArgMin()
