"""Find the swapped tensors which, once dense, stay dense in their loop.

A tensor X which FormatSwappingAnalysisPass swaps in a loop L stays dense in
L once it is dense when every write of X in L is an in-place update whose op
has the fill of X as its identity, e.g.

    X[i] or= Y[i]       (X of fill false)
    X[i] and= Y[i]      (X of fill true)

as op(x, fill) = x leaves every entry of X which is not fill as it is, so
the entries of X which are not fill only grow. FormatSwapping then skips the
test of the density of the dense buffer of X, which reads all of it, after
each write.
"""

from __future__ import annotations

from finch.algebra.algebra import is_identity
from finch.tensor import FiberTensorFType

from ...ir.core_nodes import Alias, Einsum, FixpointLoop, Function, Node, While
from ..passes import GlamPassContext, Pass
from ..utils import nested_statements
from .format_swapping_analysis import FormatSwappingAnalysisPass
from .liveness_analysis import get_definitions_in_stmt

# The tensors of each swapped loop, by the id of the loop, which stay dense
# in it once they are dense.
MonotoneSwaps = dict[int, set[Alias]]


def _keeps_non_fill(statement: Node, fmt: FiberTensorFType) -> bool:
    """Whether statement is an in-place update whose op has the fill of fmt
    as its identity."""
    return (
        isinstance(statement, Einsum)
        and statement.is_inplace
        and is_identity(statement.op.val.ftype, fmt.fill_value)
    )


def _stays_dense(tns: Alias, loop: While | FixpointLoop, fmt: FiberTensorFType) -> bool:
    """Whether every write of tns, of format fmt, in loop keeps its entries
    which are not fill."""
    writes = [
        statement
        for statement in nested_statements(loop.bodies)
        if tns in get_definitions_in_stmt(statement)
    ]
    return bool(writes) and all(_keeps_non_fill(s, fmt) for s in writes)


class MonotoneSwapAnalysisPass(Pass[Function]):
    """Pass that finds the tensors swapped in each loop which stay dense in it
    once they are dense. Runs after FormatSwappingAnalysisPass on the same
    program, as both know the loops by id."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        swaps = context.get_result(FormatSwappingAnalysisPass)
        loops = {
            id(statement): statement
            for statement in nested_statements(program.body.bodies)
            if isinstance(statement, (While, FixpointLoop))
        }
        result: MonotoneSwaps = {}
        for loop_id, tensors in swaps.items():
            stays_dense = {
                tns
                for tns, dense_format, _ in tensors
                if _stays_dense(tns, loops[loop_id], dense_format)
            }
            if stays_dense:
                result[loop_id] = stays_dense
        context.set_result(self, result)
        return program
