"""Check that each custom kernel call reads and writes tensors of the formats
its kernel takes and returns.

    G_T = transpose(G)       G is Dense(SparseList), and G_T has its format
    d = out_degree(G)        G is Dense(SparseList), and d is
                             Dense(Element(0)) of Int64
    c = stored(X)            X is any tensor, and c is Scalar(0) of Int64
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from finch.algebra import TensorFType

from ...ir.core_nodes import Alias, CustomKernelCall, Function
from ...ir.formats import fiber_ftype
from ..passes import GlamPassContext, Pass
from ..utils import is_dense_sparse_list


# The format of the out-degrees glam_out_degree returns.
OUT_DEGREE_FORMAT = fiber_ftype(("Dense",), np.int64(0))

# The format of the count glam_stored returns.
STORED_FORMAT = fiber_ftype((), np.int64(0))


def verify_custom_kernel_call(
    call: CustomKernelCall, formats: Mapping[Alias, TensorFType]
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


class VerifyCustomKernelCalls(Pass[Function]):
    """Pass that checks the formats of the tensors of each custom kernel call."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        for block in context.cfg.blocks.values():
            for statement in block.statements:
                if isinstance(statement, CustomKernelCall):
                    verify_custom_kernel_call(statement, context.formats)
        return program
