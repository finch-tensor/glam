from finch.algebra import ffuncs

from glam.ir import logic_nodes as lgc
from glam.passes.logic_optimize.inline_single_read_intermediates import (
    inline_single_read_intermediates,
)

i, j = lgc.Field("i"), lgc.Field("j")
D, D_mask, G, E = (lgc.Alias(name) for name in ("D", "D_mask", "G", "E"))

# D_mask[j] min= D[i] + G[i, j]
MASK_RHS = lgc.Aggregate(
    lgc.Literal(ffuncs.min),
    lgc.Literal(float("inf")),
    lgc.MapJoin(lgc.Literal(ffuncs.add), (lgc.Table(D, (i,)), lgc.Table(G, (i, j)))),
    (i,),
)
DEFINE_MASK = lgc.Query(lgc.Table(D_mask, (j,)), MASK_RHS)


def _min_into(lhs: lgc.Alias, arg: lgc.LogicExpression) -> lgc.Query:
    """lhs[j] = min(arg, D[j])"""
    return lgc.Query(
        lgc.Table(lhs, (j,)),
        lgc.MapJoin(lgc.Literal(ffuncs.min), (arg, lgc.Table(D, (j,)))),
    )


def test_inlines_an_intermediate_read_once():
    plan = lgc.Plan(
        (DEFINE_MASK, _min_into(D, lgc.Table(D_mask, (j,))), lgc.Produces((D,)))
    )
    assert inline_single_read_intermediates(plan) == lgc.Plan(
        (_min_into(D, MASK_RHS), lgc.Produces((D,)))
    )


def test_keeps_an_intermediate_the_plan_produces():
    plan = lgc.Plan(
        (
            DEFINE_MASK,
            _min_into(D, lgc.Table(D_mask, (j,))),
            lgc.Produces((D, D_mask)),
        )
    )
    assert inline_single_read_intermediates(plan) is plan


def test_keeps_an_intermediate_read_twice():
    plan = lgc.Plan(
        (
            DEFINE_MASK,
            _min_into(D, lgc.Table(D_mask, (j,))),
            _min_into(E, lgc.Table(D_mask, (j,))),
            lgc.Produces((D, E)),
        )
    )
    assert inline_single_read_intermediates(plan) is plan


def test_keeps_an_intermediate_whose_operands_are_overwritten_before_the_read():
    plan = lgc.Plan(
        (
            DEFINE_MASK,
            lgc.Query(lgc.Table(D, (j,)), lgc.Literal(0.0)),
            _min_into(E, lgc.Table(D_mask, (j,))),
            lgc.Produces((D, E)),
        )
    )
    assert inline_single_read_intermediates(plan) is plan


def test_keeps_an_intermediate_broadcast_over_its_fields():
    # B[i, j] = A[i] is broadcast over j, so the sum over j of B is not the
    # sum over j of A.
    A, B, C = (lgc.Alias(name) for name in ("A", "B", "C"))
    plan = lgc.Plan(
        (
            lgc.Query(lgc.Table(B, (i, j)), lgc.Table(A, (i,))),
            lgc.Query(
                lgc.Table(C, (i,)),
                lgc.Aggregate(
                    lgc.Literal(ffuncs.add), lgc.Literal(0), lgc.Table(B, (i, j)), (j,)
                ),
            ),
            lgc.Produces((C,)),
        )
    )
    assert inline_single_read_intermediates(plan) is plan


def test_inlines_a_chain_of_intermediates():
    # X[j] = D[j]; Y[j] = X[j] + 1; E[j] = min(Y[j], D[j])
    X, Y = lgc.Alias("X"), lgc.Alias("Y")
    x_rhs = lgc.Table(D, (j,))
    y_rhs = lgc.MapJoin(lgc.Literal(ffuncs.add), (lgc.Table(X, (j,)), lgc.Literal(1.0)))
    plan = lgc.Plan(
        (
            lgc.Query(lgc.Table(X, (j,)), x_rhs),
            lgc.Query(lgc.Table(Y, (j,)), y_rhs),
            _min_into(E, lgc.Table(Y, (j,))),
            lgc.Produces((E,)),
        )
    )
    inlined_y = lgc.MapJoin(lgc.Literal(ffuncs.add), (x_rhs, lgc.Literal(1.0)))
    assert inline_single_read_intermediates(plan) == lgc.Plan(
        (_min_into(E, inlined_y), lgc.Produces((E,)))
    )
