"""Check that each custom constructor reads and writes tensors of the formats
its kernel takes and returns.

    G_T = transpose(G)       G is Dense(SparseList), and G_T has its format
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
from ..utils import is_dense_sparse_list


# The format of the out-degrees glam_out_degree returns.
OUT_DEGREE_FORMAT = fiber_ftype(("Dense",), np.int64(0))

# The format of the count glam_stored returns.
STORED_FORMAT = fiber_ftype((), np.int64(0))

# The format of the diagonal glam_diagonal returns.
DIAGONAL_FORMAT = fiber_ftype(("Dense", "SparseList"), np.False_)


def verify_custom_constructor(
    call: CustomConstructor, formats: Mapping[Alias, TensorFType]
) -> None:
    """Raise a ValueError if call reads or writes a tensor of a format its
    kernel does not take or return."""
    (source,) = call.args
    name = call.name.val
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
    if name == "transpose" and out != formats[source]:
        raise ValueError(
            f"{call.tns.name} must have the format of {source.name}, {formats[source]},"
            f" to hold its transpose, but is {out}"
        )
    if name == "out_degree" and out != OUT_DEGREE_FORMAT:
        raise ValueError(
            f"{call.tns.name} must be {OUT_DEGREE_FORMAT} to hold the out"
            f" degrees of {source.name}, but is {out}"
        )


class VerifyCustomConstructors(Pass[Function]):
    """Pass that checks the formats of the tensors of each custom constructor."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        for block in context.cfg.blocks.values():
            for statement in block.statements:
                if isinstance(statement, CustomConstructor):
                    verify_custom_constructor(statement, context.formats)
        return program
