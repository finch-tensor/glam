"""Check that each custom constructor reads and writes tensors of the formats
its kernel takes and returns.

    P = transpose(X, 1, 0)   X is any tensor, the axes are a permutation of
                             its axes, and P has its format
    f = has_transpose(X, 1, 0)
                             as transpose, and f is Scalar(false) of Bool
    d = out_degree(G)        G is Dense(SparseList), and d is
                             Dense(Element(0)) of Int64
    c = stored(X)            X is any tensor, and c is Scalar(0) of Int64
    I = diagonal(n)          n is a scalar, and I is
                             Dense(SparseList(Element(false))) of Bool
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from finch.algebra import TensorFType

from ...ir.core_nodes import Alias, CustomConstructor, Function
from ...ir.formats import fiber_ftype
from ..passes import GlamPassContext, Pass
from ..utils import is_dense_sparse_list, is_permutation, transpose_perm


# The format of the out-degrees glam_out_degree returns.
OUT_DEGREE_FORMAT = fiber_ftype(("Dense",), np.int64(0))

# The format of the count glam_stored returns.
STORED_FORMAT = fiber_ftype((), np.int64(0))

# The format of the flag glam_has_transpose returns.
HAS_TRANSPOSE_FORMAT = fiber_ftype((), np.False_)

# The format of the diagonal glam_diagonal returns.
DIAGONAL_FORMAT = fiber_ftype(("Dense", "SparseList"), np.False_)


def verify_custom_constructor(
    call: CustomConstructor, formats: Mapping[Alias, TensorFType]
) -> None:
    """Raise a ValueError if call reads or writes a tensor of a format its
    kernel does not take or return."""
    name = call.name.val
    if name in ("transpose", "has_transpose"):
        _verify_transpose(call, formats)
        return
    (source,) = call.args
    out = formats[call.tns]
    if name == "stored":
        if out != STORED_FORMAT:
            raise ValueError(
                f"{call.tns.name} must be {STORED_FORMAT} to hold the stored"
                f" count of {source.name}, but is {out}"
            )
        return
    if name == "diagonal":
        if formats[source].ndim != 0:
            raise ValueError(
                f"diagonal takes a scalar, but {source.name} is {formats[source]}"
            )
        if out != DIAGONAL_FORMAT:
            raise ValueError(
                f"{call.tns.name} must be {DIAGONAL_FORMAT} to hold a diagonal,"
                f" but is {out}"
            )
        return
    if not is_dense_sparse_list(formats[source]):
        raise ValueError(
            f"{name} takes a Dense(SparseList) matrix, but {source.name} is"
            f" {formats[source]}"
        )
    if name == "out_degree" and out != OUT_DEGREE_FORMAT:
        raise ValueError(
            f"{call.tns.name} must be {OUT_DEGREE_FORMAT} to hold the out"
            f" degrees of {source.name}, but is {out}"
        )


def _verify_transpose(
    call: CustomConstructor, formats: Mapping[Alias, TensorFType]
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
                if isinstance(statement, CustomConstructor):
                    verify_custom_constructor(statement, context.formats)
        return program
