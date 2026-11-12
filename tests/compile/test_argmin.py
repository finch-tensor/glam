import math

import numpy as np
from finch import finch_notation as ntn
from finch.algebra import ffuncs
from finch.symbolic import PostOrderDFS

from glam.compile.notation_lowerer import NotationLowerer
from glam.ir.core_nodes import Access, Alias, PointwiseCall, Einsum, Index, Literal
from glam.ir.formats import fiber_ftype
from glam.ir.operators import argmin
from glam.passes.core_optimize.loop_ordering import order_loops
from glam.passes.utils import reduction_init

D, G, P = Alias("D"), Alias("G"), Alias("P")
i, j = Index("i"), Index("j")
FTYPES = {
    D: fiber_ftype(("Dense",), np.float64(math.inf)),
    G: fiber_ftype(("Dense", "SparseList"), np.float64(math.inf)),
    P: fiber_ftype(("Dense",), np.int64(-1)),
}


def _lower(body):
    bodies = order_loops((body,))
    inits = tuple(reduction_init(body, FTYPES) for body in bodies)
    return NotationLowerer().lower_block(bodies, (P,), FTYPES, inits)


def _parents():
    """P[j] argmin= D[i] + G[i, j]."""
    return Einsum(
        Literal(argmin),
        P,
        (j,),
        PointwiseCall(Literal(ffuncs.add), (Access(D, (i,)), Access(G, (i, j)))),
    )


def test_argmin_reduces_value_index_tuples_into_a_temp():
    function = _lower(_parents())

    (temp,) = (arg for arg in function.args if "P_argmin" in arg.name)
    # The values start at the identity of min, and the indices at the fill of P.
    assert temp.type_.fill_value.value == (math.inf, -1)
    (reduce,) = (
        node
        for node in PostOrderDFS(function.body)
        if isinstance(node, ntn.Increment) and node.lhs.mode.op.val is ffuncs.minby
    )
    match reduce.rhs:
        case ntn.Call(ntn.Literal(op), (_, ntn.Variable() as idx)):
            assert op is ffuncs.make_tuple
            assert idx.name.startswith("#i")
        case _:
            raise AssertionError(f"Expected a (value, index) tuple, got {reduce.rhs}")


def test_argmin_writes_the_index_of_each_tuple():
    function = _lower(_parents())

    (write,) = (
        node
        for node in PostOrderDFS(function.body)
        if isinstance(node, ntn.Increment)
        and isinstance(node.rhs, ntn.Call)
        and node.rhs.op.val is ffuncs.last
    )
    assert write.lhs.mode.op.val == ffuncs.init_write(np.int64(-1))
