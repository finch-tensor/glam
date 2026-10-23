import math

import numpy as np
from finch import finch_notation as ntn
from finch.algebra import ffuncs
from finch.symbolic import PostOrderDFS

from glam.compile.notation_lowerer import NotationLowerer
from glam.ir.core_nodes import Access, Alias, Call, Einsum, Index, Literal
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
        Call(Literal(ffuncs.add), (Access(D, (i,)), Access(G, (i, j)))),
    )


def test_argmin_reduces_the_minimum_into_a_temp():
    function = _lower(_parents())

    (temp,) = (arg for arg in function.args if "P_argmin" in arg.name)
    # The minimum starts at the identity of min.
    assert temp.type_.fill_value.value == math.inf
    (reduce,) = (
        node
        for node in PostOrderDFS(function.body)
        if isinstance(node, ntn.Increment) and node.lhs.mode.op.val is ffuncs.min
    )
    assert reduce.lhs.tns.type == temp.type_


def test_argmin_writes_each_index_reaching_the_minimum():
    function = _lower(_parents())

    (guard,) = (
        node
        for node in PostOrderDFS(function.body)
        if isinstance(node, ntn.If) and isinstance(node.body, ntn.Increment)
    )
    calls = [
        node.op.val for node in PostOrderDFS(guard.cond) if isinstance(node, ntn.Call)
    ]
    # The arg equals the minimum, which is not the identity of min.
    assert ffuncs.same in calls
    assert ffuncs.not_same in calls
    write = guard.body
    assert write.lhs.mode.op.val is ffuncs.overwrite
    assert isinstance(write.rhs, ntn.Variable) and write.rhs.name.startswith("#i")



def test_argmin_skips_terms_which_are_never_least():
    """P[j] argmin= D[i] + where(I[i, j], Inf, G[i, j]) skips I instead."""
    I = Alias("I")
    ftypes = {**FTYPES, I: fiber_ftype(("Dense", "SparseList"), np.False_)}
    masked = Call(
        Literal(ffuncs.where),
        (Access(I, (i, j)), Literal(math.inf), Access(G, (i, j))),
    )
    body = Einsum(
        Literal(argmin), P, (j,), Call(Literal(ffuncs.add), (Access(D, (i,)), masked))
    )
    (body,) = order_loops((body,))
    function = NotationLowerer().lower_block(
        (body,), (P,), ftypes, (reduction_init(body, ftypes),)
    )

    calls = [
        node.op.val for node in PostOrderDFS(function.body) if isinstance(node, ntn.Call)
    ]
    assert ffuncs.where not in calls
    assert ffuncs.logical_not in calls
