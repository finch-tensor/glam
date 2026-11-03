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


class _StructuralFType(SingletonOperatorFType):
    """The ftype of first, second and secondi, which LowerStructuralOps
    rewrites into where calls before anything evaluates them."""

    arity = 2

    def __init__(self, op: "_Structural"):
        self._op = op

    @property
    def operator(self):
        return self._op

    @property
    def struct_name(self):
        return f"{self._op!r}FType"

    def __eq__(self, other):
        return isinstance(other, _StructuralFType) and other._op is self._op

    def __hash__(self):
        return hash((_StructuralFType, repr(self._op)))

    def return_type(self, a: FType, b: FType) -> FType:
        return self._op.select_type(a, b)


class _Structural(FinchOperator):
    """A GraphBLAS multiplicative operator applied structurally: it only
    produces a value where both of its operands are stored. first(a, b) is
    a, second(a, b) is b, and secondi(a, b) is the first index of the access
    b, which is the reduced index of y[i] min= secondi(A[i, k], x[k])."""

    def __init__(self, name: str):
        self._name = name

    def __call__(self, *args: Any) -> Any:
        raise NotImplementedError(f"{self._name} is lowered by LowerStructuralOps")

    def __repr__(self) -> str:
        return self._name

    def select_type(self, a: FType, b: FType) -> FType:
        if self._name == "first":
            return a
        if self._name == "second":
            return b
        return ftype(np.intp(0))

    @property
    def ftype(self):
        return _StructuralFType(self)


first = _Structural("first")
second = _Structural("second")
secondi = _Structural("secondi")


class _IndexOfFType(SingletonOperatorFType):
    @property
    def operator(self):
        return index_of

    arity = 1

    def return_type(self, *args: FType) -> FType:
        return ftype(np.intp(0))


class _IndexOf(FinchOperator):
    """index_of(A[k, ...]) is the value of the loop over k, the first index
    of its access. secondi lowers to it, and the notation lowerer replaces it
    by the loop variable."""

    def __call__(self, *args: Any) -> Any:
        raise NotImplementedError("index_of is lowered to its loop variable")

    def __repr__(self) -> str:
        return "index_of"

    @property
    def ftype(self):
        return _IndexOfFType()


index_of = _IndexOf()
