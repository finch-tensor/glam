"""Check that each custom constructor reads and writes tensors of the formats
its kernel takes and returns.

    P = transpose(X, 1, 0)   X is any tensor, the axes are a permutation of
                             its axes, and P has its format
    f = has_transpose(X, 1, 0)
                             as transpose, and f is Scalar(false) of Bool
    c = stored(X)            X is any tensor, and c is Scalar(0.0) of Float64
    c = stored(X, 1)         as stored, and the level is one of the levels
                             of X
    c = nnz(X, 1)            as stored, and X is in the DenseNnzRegistry
    I = diagonal(n)          n is a scalar, and I is
                             Dense(SparseList(Element(false))) of Bool
    r = arange(n)            n is a scalar, and r is Dense(Element(0)) of
                             Int64, holding 0, 1, ..., n - 1
    d = outdegree(G)         G is a matrix, Dense over its rows, whose rows
                             are Dense, SparseList or SparseByteMap, and d is
                             Dense(Element(0.0)) of Float64
    n = size(X, 0)           X is any tensor, the axis is one of its axes,
                             and n is Scalar(0) of Int64
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from finch.algebra import TensorFType
from finch.tensor import FiberTensorFType

from ...ir.core_nodes import (
    Alias,
    Function,
    FunctionCall,
    SIZE,
)
from ...ir.formats import fiber_ftype, level_names
from ..passes import GlamPassContext, Pass
from ..utils import SIZE_FORMAT, is_permutation, transpose_perm


# The format of the positions per position glam_dimension_size returns.
STORED_FORMAT = fiber_ftype((), np.float64(0.0))

# The format of the flag glam_has_transpose returns.
HAS_TRANSPOSE_FORMAT = fiber_ftype((), np.False_)

# The format of the diagonal glam_diagonal returns.
DIAGONAL_FORMAT = fiber_ftype(("Dense", "SparseList"), np.False_)

# The format of the range glam_arange returns.
ARANGE_FORMAT = fiber_ftype(("Dense",), np.int64(0))

# The format of the row lengths glam_outdegree returns.
OUTDEGREE_FORMAT = fiber_ftype(("Dense",), np.float64(0.0))

# The row levels glam_outdegree reads the lengths of.
OUTDEGREE_ROW_LEVELS = ("Dense", "SparseList", "SparseByteMap")


def verify_custom_constructor(
    call: FunctionCall, formats: Mapping[Alias, TensorFType]
) -> None:
    """Raise a ValueError if call reads or writes a tensor of a format its
    kernel does not take or return."""
    name = call.name.val
    if name in ("transpose", "has_transpose"):
        _verify_transpose(call, formats)
        return
    if name in ("stored", "nnz"):
        _verify_stored(call, formats)
        return
    if name == "outdegree":
        _verify_outdegree(call, formats)
        return
    if name == SIZE:
        _verify_size(call, formats)
        return
    (source,) = call.args
    out = formats[call.tns]
    if formats[source].ndim != 0:
        raise ValueError(
            f"{name} takes a scalar, but {source.name} is {formats[source]}"
        )
    expected, held = (
        (ARANGE_FORMAT, "a range") if name == "arange" else (DIAGONAL_FORMAT, "a diagonal")
    )
    if out != expected:
        raise ValueError(
            f"{call.tns.name} must be {expected} to hold {held}, but is {out}"
        )


def _verify_size(call: FunctionCall, formats: Mapping[Alias, TensorFType]) -> None:
    source, axis = call.args
    out = formats[call.tns]
    if out != SIZE_FORMAT:
        raise ValueError(
            f"{call.tns.name} must be {SIZE_FORMAT} to hold the extent of an"
            f" axis of {source.name}, but is {out}"
        )
    ndim = formats[source].ndim
    if not 0 <= axis.val < ndim:
        raise ValueError(
            f"size takes an axis of {source.name}, {formats[source]}, but got"
            f" {axis.val}"
        )


def _verify_outdegree(
    call: FunctionCall, formats: Mapping[Alias, TensorFType]
) -> None:
    (source,) = call.args
    fmt = formats.get(source)
    levels = level_names(fmt) if isinstance(fmt, FiberTensorFType) else ()
    if len(levels) != 2 or levels[0] != "Dense" or levels[1] not in OUTDEGREE_ROW_LEVELS:
        raise ValueError(
            f"outdegree takes a matrix Dense over its rows, with rows one of"
            f" {', '.join(OUTDEGREE_ROW_LEVELS)}, but {source.name} is {fmt}"
        )
    out = formats[call.tns]
    if out != OUTDEGREE_FORMAT:
        raise ValueError(
            f"{call.tns.name} must be {OUTDEGREE_FORMAT} to hold the out-degrees"
            f" of {source.name}, but is {out}"
        )


def _verify_stored(
    call: FunctionCall, formats: Mapping[Alias, TensorFType]
) -> None:
    source, *levels = call.args
    out = formats[call.tns]
    if out != STORED_FORMAT:
        raise ValueError(
            f"{call.tns.name} must be {STORED_FORMAT} to hold the stored"
            f" count of {source.name}, but is {out}"
        )
    ndim = formats[source].ndim
    if any(not 0 <= level.val < ndim for level in levels):
        raise ValueError(
            f"{call.name.val} takes a level of {source.name}, {formats[source]}, but got"
            f" {levels[0].val}"
        )


def _verify_transpose(
    call: FunctionCall, formats: Mapping[Alias, TensorFType]
) -> None:
    source = call.args[0]
    perm = transpose_perm(call)
    if not is_permutation(perm, formats[source].ndim):
        raise ValueError(
            f"{perm} is not a permutation of the axes of {source.name},"
            f" {formats[source]}"
        )
    out = formats[call.tns]
    if call.name.val == "has_transpose":
        if out != HAS_TRANSPOSE_FORMAT:
            raise ValueError(
                f"{call.tns.name} must be {HAS_TRANSPOSE_FORMAT} to hold whether"
                f" a transpose of {source.name} was provided, but is {out}"
            )
    elif out != formats[source]:
        raise ValueError(
            f"{call.tns.name} must have the format of {source.name}, {formats[source]},"
            f" to hold its transpose, but is {out}"
        )


class VerifyCustomConstructors(Pass[Function]):
    """Pass that checks the formats of the tensors of each custom constructor."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        for block in context.cfg.blocks.values():
            for statement in block.statements:
                if isinstance(statement, FunctionCall) and not statement.is_allocation:
                    verify_custom_constructor(statement, context.formats)
                    _verify_registered(statement, context)
        return program


def _verify_registered(call: FunctionCall, context: GlamPassContext) -> None:
    """Raise a ValueError if call reads the nnz of a tensor no kernel
    counts."""
    if call.name.val == "nnz" and call.args[0] not in context.dense_nnz:
        raise ValueError(
            f"nnz reads the count of {call.args[0].name}, which is not in the"
            " DenseNnzRegistry"
        )
