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


def _uint64_bits(a: Any) -> tuple[np.ndarray, np.dtype]:
    """The bits of the Int64 or UInt64 a as a UInt64 array, and its dtype."""
    x = np.asarray(a)
    if x.dtype not in (np.int64, np.uint64):
        raise TypeError(f"Expected Int64 or UInt64 values, got {x.dtype}")
    return x.astype(x.dtype, copy=True).view(np.uint64), x.dtype


def _from_uint64_bits(bits: np.ndarray, dtype: np.dtype) -> Any:
    """The values of dtype with the bits of the UInt64 array bits."""
    result = bits.view(dtype)
    return result[()] if result.ndim == 0 else result


class _RandomFType(SingletonOperatorFType):
    """The ftype of xorshift64 and splitmix64, which map a state to a state
    of the same type."""

    arity = 1

    def __init__(self, op: "_Random"):
        self._op = op

    @property
    def operator(self):
        return self._op

    @property
    def struct_name(self):
        return f"{self._op._name}FType"

    def __eq__(self, other):
        return isinstance(other, _RandomFType) and other._op is self._op

    def __hash__(self):
        return hash((_RandomFType, self._op._name))

    def return_type(self, a: FType) -> FType:
        return a


class _Random(FinchOperator):
    """A step of a random number generator on the 64 bits of an Int64 or
    UInt64 value as an unsigned integer, so >> is a logical shift and
    arithmetic wraps. Int64 values are reinterpreted, returning the Int64
    with the bits of the result. Compiled kernels call the Julia function
    glam_<name> (backend/kernels/random.jl)."""

    def __init__(self, name: str, step):
        self._name = name
        self._step = step

    def __call__(self, a: Any) -> Any:
        bits, dtype = _uint64_bits(a)
        with np.errstate(over="ignore"):
            return _from_uint64_bits(self._step(bits), dtype)

    def __repr__(self) -> str:
        # The Julia function compiled kernels call.
        return f"glam_{self._name}"

    @property
    def ftype(self):
        return _RandomFType(self)


def _xorshift64_step(s: np.ndarray) -> np.ndarray:
    s ^= s << np.uint64(13)
    s ^= s >> np.uint64(7)
    s ^= s << np.uint64(17)
    return s


def _splitmix64_step(s: np.ndarray) -> np.ndarray:
    z = s + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


# xorshift64(x) is the state after x of the xorshift64 generator (Marsaglia,
# "Xorshift RNGs", 2003), as LAGraph_Random_Next advances each state:
# x ^= x << 13; x ^= x >> 7; x ^= x << 17. Every nonzero state is followed
# by a nonzero state, and 0 by 0.
xorshift64 = _Random("xorshift64", _xorshift64_step)

# splitmix64(x) is the state LAGraph_Random_Seed gives the entry i of its
# State vector for seed when x = i + seed: splitmix64 (mix64variant13), which
# is never 0, so it starts xorshift64.
splitmix64 = _Random("splitmix64", _splitmix64_step)


class _UDivFType(SingletonOperatorFType):
    @property
    def operator(self):
        return udiv

    arity = 2

    def return_type(self, a: FType, b: FType) -> FType:
        return ftype(np.float64(0.0))


class _UDiv(FinchOperator):
    """udiv(a, b) is a, the 64 bits of an Int64 or UInt64 as an unsigned
    integer, divided by b in Float64, as C divides a uint64_t cast to double,
    such as a random state of xorshift64 by a degree in
    LAGraph_MaximalMatching. Compiled kernels call the Julia function
    glam_udiv (backend/kernels/random.jl)."""

    def __call__(self, a: Any, b: Any) -> Any:
        bits, _ = _uint64_bits(a)
        result = bits.astype(np.float64) / np.asarray(b, dtype=np.float64)
        return result[()] if result.ndim == 0 else result

    def __repr__(self) -> str:
        return "glam_udiv"

    @property
    def ftype(self):
        return _UDivFType()


udiv = _UDiv()
