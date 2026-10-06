from finch.algebra import ffuncs

from glam.ir import logic_nodes as lgc
from glam.passes.logic_optimize.query_into_conversion import convert_query_into

i, j = lgc.Field("i"), lgc.Field("j")
D, G = lgc.Alias("D"), lgc.Alias("G")
INF = float("inf")

D_j = lgc.Table(D, (j,))
# D[i] + G[i, j]
ARG = lgc.MapJoin(lgc.Literal(ffuncs.add), (lgc.Table(D, (i,)), lgc.Table(G, (i, j))))
FOLD = lgc.QueryInto(D_j, lgc.Literal(ffuncs.min), ARG)


def _min_reduction(init) -> lgc.Aggregate:
    return lgc.Aggregate(lgc.Literal(ffuncs.min), init, ARG, (i,))


def _convert(*bodies: lgc.LogicNode) -> tuple[lgc.LogicNode, ...]:
    return convert_query_into(lgc.Plan((*bodies, lgc.Produces((D,))))).bodies[:-1]


def test_converts_a_map_of_the_alias_and_a_reduction_from_identity():
    query = lgc.Query(
        D_j,
        lgc.MapJoin(lgc.Literal(ffuncs.min), (D_j, _min_reduction(lgc.Literal(INF)))),
    )
    assert _convert(query) == (FOLD,)


def test_converts_a_reduction_first_map_for_a_commutative_op():
    query = lgc.Query(
        D_j,
        lgc.MapJoin(lgc.Literal(ffuncs.min), (_min_reduction(lgc.Literal(INF)), D_j)),
    )
    assert _convert(query) == (FOLD,)


def test_keeps_a_reduction_which_does_not_start_from_the_identity():
    query = lgc.Query(
        D_j,
        lgc.MapJoin(lgc.Literal(ffuncs.min), (D_j, _min_reduction(lgc.Literal(0.0)))),
    )
    assert _convert(query) == (query,)


def test_keeps_a_map_whose_op_differs_from_the_reduction():
    query = lgc.Query(
        D_j,
        lgc.MapJoin(lgc.Literal(ffuncs.add), (D_j, _min_reduction(lgc.Literal(INF)))),
    )
    assert _convert(query) == (query,)


def test_keeps_a_map_of_another_alias():
    query = lgc.Query(
        D_j,
        lgc.MapJoin(
            lgc.Literal(ffuncs.min),
            (lgc.Table(G, (j,)), _min_reduction(lgc.Literal(INF))),
        ),
    )
    assert _convert(query) == (query,)
