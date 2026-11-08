"""The nnz counts of the dense buffers of tensors of several formats.

A dense level stores every position, so the positions it stores say nothing of
how many entries are not fill. FormatSwapping registers the dense buffer of
each tensor it swaps here, with a hidden count of its entries which are not
fill. The program reads the count only through

    c = nnz(X, level)

which is stored(X, level) with the innermost level counting the entries of X
which are not fill. The notation lowerer makes every kernel which writes X
return its count, so the count is never written in Glam IR.
"""

from __future__ import annotations

import numpy as np
from finch.algebra import TensorFType
from finch.symbolic import gensym

from ..ir.core_nodes import Alias
from ..ir.formats import fiber_ftype

# The format of the hidden count of a registered tensor.
NNZ_COUNT_FORMAT = fiber_ftype((), np.int64(0))


class DenseNnzRegistry:
    """The hidden count of the entries which are not fill of each registered
    dense tensor."""

    def __init__(self):
        self.counts: dict[Alias, Alias] = {}

    def register(self, tns: Alias, formats: dict[Alias, TensorFType]) -> Alias:
        """Register tns, adding the format of its count to formats, and
        return its count."""
        count = self.counts.get(tns)
        if count is None:
            count = Alias(gensym(f"{tns.name}_nnz_count"))
            formats[count] = NNZ_COUNT_FORMAT
            self.counts[tns] = count
        return count

    def count(self, tns: Alias) -> Alias | None:
        return self.counts.get(tns)

    def __contains__(self, tns: object) -> bool:
        return tns in self.counts

    def __bool__(self) -> bool:
        return bool(self.counts)

