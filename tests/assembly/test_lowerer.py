import pytest
from glam.assembly.lowerer import GlamAssemblyLowerer
from glam.frontend import nodes as frontend
from glam.frontend.op import promote_min, operator, overwrite
from finchlite.finch_logic import nodes as lgc
from finch import FinchJLTensor
from finch.julia import jl
import numpy as np


@pytest.mark.parametrize(
    "einsum_ast, bindings, expected_lgc_ast",
    [
        (
            frontend.Einsum(
                frontend.Literal(overwrite),
                False,
                frontend.Alias("G"),
                (frontend.Index("i"), frontend.Index("j")),
                frontend.Call(
                    frontend.Literal(operator.add),
                    (
                        frontend.Access(
                            frontend.Alias("G"),
                            (frontend.Index("i"), frontend.Index("j")),
                        ),
                        frontend.Access(
                            frontend.Alias("B"),
                            (frontend.Index("i"), frontend.Index("j")),
                        ),
                    ),
                ),
            ),
            {
                lgc.Alias("G"): FinchJLTensor(
                    jl.Tensor(
                        jl.Dense(jl.Dense(jl.Element(1))),
                        np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]]),
                    )
                ),
                lgc.Alias("B"): FinchJLTensor(
                    jl.Tensor(
                        jl.Dense(jl.Dense(jl.Element(1))),
                        np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]]),
                    )
                ),
            },
            lgc.Query(
                lgc.Alias("G"),
                lgc.MapJoin(
                    lgc.Literal(operator.add),
                    (
                        lgc.Table(lgc.Alias("G"), (lgc.Field("i"), lgc.Field("j"))),
                        lgc.Table(lgc.Alias("B"), (lgc.Field("i"), lgc.Field("j"))),
                    ),
                ),
            ),
        ),
        (
            frontend.Einsum(
                frontend.Literal(promote_min),
                False,
                frontend.Alias("G"),
                (frontend.Index("i"), frontend.Index("j")),
                frontend.Call(
                    frontend.Literal(operator.add),
                    (
                        frontend.Access(
                            frontend.Alias("G"),
                            (frontend.Index("i"), frontend.Index("k")),
                        ),
                        frontend.Access(
                            frontend.Alias("G"),
                            (frontend.Index("k"), frontend.Index("j")),
                        ),
                    ),
                ),
            ),
            {
                lgc.Alias("G"): FinchJLTensor(
                    jl.Tensor(
                        jl.Dense(jl.Dense(jl.Element(1))),
                        np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]]),
                    )
                ),
            },
            lgc.Query(
                lgc.Alias("G"),
                lgc.Aggregate(
                    lgc.Literal(promote_min),
                    lgc.Literal(1),
                    lgc.MapJoin(
                        lgc.Literal(operator.add),
                        (
                            lgc.Table(lgc.Alias("G"), (lgc.Field("i"), lgc.Field("k"))),
                            lgc.Table(lgc.Alias("G"), (lgc.Field("k"), lgc.Field("j"))),
                        ),
                    ),
                    (lgc.Field("k"),),
                ),
            ),
        ),
        (
            frontend.Einsum(
                frontend.Literal(promote_min),
                True,
                frontend.Alias("G"),
                (frontend.Index("i"), frontend.Index("j")),
                frontend.Call(
                    frontend.Literal(operator.add),
                    (
                        frontend.Access(
                            frontend.Alias("G"),
                            (frontend.Index("i"), frontend.Index("k")),
                        ),
                        frontend.Access(
                            frontend.Alias("G"),
                            (frontend.Index("k"), frontend.Index("j")),
                        ),
                    ),
                ),
            ),
            {
                lgc.Alias("G"): FinchJLTensor(
                    jl.Tensor(
                        jl.Dense(jl.Dense(jl.Element(1))),
                        np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]]),
                    )
                ),
            },
            lgc.Query(
                lgc.Alias("G"),
                lgc.MapJoin(
                    lgc.Literal(promote_min),
                    (
                        lgc.Table(lgc.Alias("G"), (lgc.Field("i"), lgc.Field("j"))),
                        lgc.Aggregate(
                            lgc.Literal(promote_min),
                            lgc.Literal(1),
                            lgc.MapJoin(
                                lgc.Literal(operator.add),
                                (
                                    lgc.Table(
                                        lgc.Alias("G"), (lgc.Field("i"), lgc.Field("k"))
                                    ),
                                    lgc.Table(
                                        lgc.Alias("G"), (lgc.Field("k"), lgc.Field("j"))
                                    ),
                                ),
                            ),
                            (lgc.Field("k"),),
                        ),
                    ),
                ),
            ),
        ),
    ],
)
def test_lower_einsum_to_finch_logic(einsum_ast, bindings, expected_lgc_ast):
    lowerer = GlamAssemblyLowerer(None)
    lgc_ast = lowerer._lower_einsum_to_finch_logic(einsum_ast, bindings)
    assert lgc_ast == expected_lgc_ast
