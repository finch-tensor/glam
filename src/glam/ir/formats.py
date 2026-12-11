"""Finch tensor formats: the levels GLAM supports, and the ftypes of the
finch-tensor tensors built from them."""

from __future__ import annotations

from typing import Any

import numpy as np
from finch.algebra import as_fill
from finch.tensor import FiberTensor, FiberTensorFType
from finch.tensor.level.dense_level import DenseLevelFType
from finch.tensor.level.element_level import ElementLevelFType
from finch.tensor.level.sparse_bytemap_level import SparseByteMapLevelFType
from finch.tensor.level.sparse_hash_level import SparseHashLevelFType
from finch.tensor.level.sparse_list_level import SparseListLevelFType

# The finch-tensor ftypes of the levels GLAM supports, by name.
LEVEL_FTYPES = {
    "Dense": DenseLevelFType,
    "SparseList": SparseListLevelFType,
    "SparseByteMap": SparseByteMapLevelFType,
    "SparseHash": SparseHashLevelFType,
}


def fiber_ftype(levels: tuple[str, ...], fill: Any) -> FiberTensorFType:
    """The ftype of a tensor with the named levels, outermost first, around
    an Element level holding fill."""
    lvl = ElementLevelFType(fill_type=as_fill(fill).ftype)
    for level in reversed(levels):
        lvl = LEVEL_FTYPES[level](lvl)
    return FiberTensorFType(lvl)


def scalar(value: Any, fill: Any = 0) -> FiberTensor:
    """A scalar holding value, in the format Scalar(fill) with fill
    of the type of value, as scalar arguments are passed."""
    arr = np.asarray(value)
    return fiber_ftype((), arr.dtype.type(fill)).from_numpy(arr)


def level_names(fmt: FiberTensorFType) -> tuple[str, ...]:
    """The names of the levels of fmt, outermost first and without its
    Element level."""
    names = {level: name for name, level in LEVEL_FTYPES.items()}
    levels = []
    lvl = fmt.lvl_t
    while not isinstance(lvl, ElementLevelFType):
        levels.append(names[type(lvl)])
        lvl = lvl.lvl_t
    return tuple(levels)


def byte_map_levels(ndim: int) -> tuple[str, ...]:
    """The levels of a tensor of ndim dimensions which may be written in any
    order: Dense levels around an innermost SparseByteMap."""
    return ("Dense",) * (ndim - 1) + ("SparseByteMap",)


def with_fill(fmt: FiberTensorFType, fill: Any) -> FiberTensorFType:
    """fmt with fill held by its Element level, of the element type of fill."""
    return fiber_ftype(level_names(fmt), fill)
