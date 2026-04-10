import pytest
from glam.assembly.schedule import COMPILE_GLAM
from glam.assembly.lowerer import GlamAssemblyLowerer
from glam.frontend import nodes as frontend
from glam.frontend.op import promote_min, operator, overwrite
from finchlite.finch_assembly import AssemblyLibrary
from finchlite.finch_logic import nodes as lgc
from finch import FinchJLTensor
from finch.julia import jl
import numpy as np


@pytest.mark.parametrize(
    "lgc_ast, bindings",
    [
        (
            lgc.Plan(
                (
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
                    lgc.Produces((lgc.Alias("G"),))
                )
            ),
            {
                lgc.Alias("G"): FinchJLTensor(
                    jl.Tensor(
                        jl.Dense(jl.Dense(jl.Element(0))),
                        np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]]),
                    )
                ),
                lgc.Alias("B"): FinchJLTensor(
                    jl.Tensor(
                        jl.Dense(jl.Dense(jl.Element(0))),
                        np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]]),
                    )
                ),
            },
        ),
        # (
        #     lgc.Plan(
        #         (
        #             lgc.Query(
        #                 lgc.Alias("G"),
        #                 lgc.Aggregate(
        #                     lgc.Literal(promote_min),
        #                     lgc.Literal(1),
        #                     lgc.MapJoin(
        #                         lgc.Literal(operator.add),
        #                         (
        #                             lgc.Table(lgc.Alias("G"), (lgc.Field("i"), lgc.Field("k"))),
        #                             lgc.Table(lgc.Alias("G"), (lgc.Field("k"), lgc.Field("j"))),
        #                         ),
        #                     ),
        #                     (lgc.Field("k"),),
        #                 ),
        #             ),
        #             lgc.Produces((lgc.Alias("G"),))
        #         )
        #     ),
        #     {
        #         lgc.Alias("G"): FinchJLTensor(
        #             jl.Tensor(
        #                 jl.Dense(jl.Dense(jl.Element(1))),
        #                 np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]]),
        #             )
        #         ),
        #     },
        # ),
        # (
        #     lgc.Plan(
        #         (
        #             lgc.Query(
        #                 lgc.Alias("G"),
        #                 lgc.MapJoin(
        #                     lgc.Literal(promote_min),
        #                     (
        #                         lgc.Table(lgc.Alias("G"), (lgc.Field("i"), lgc.Field("j"))),
        #                         lgc.Aggregate(
        #                             lgc.Literal(promote_min),
        #                             lgc.Literal(1),
        #                             lgc.MapJoin(
        #                                 lgc.Literal(operator.add),
        #                                 (
        #                                     lgc.Table(
        #                                         lgc.Alias("G"), (lgc.Field("i"), lgc.Field("k"))
        #                                     ),
        #                                     lgc.Table(
        #                                         lgc.Alias("G"), (lgc.Field("k"), lgc.Field("j"))
        #                                     ),
        #                                 ),
        #                             ),
        #                             (lgc.Field("k"),),
        #                         ),
        #                     ),
        #                 ),
        #             ),
        #             lgc.Produces((lgc.Alias("G"),))
        #         )
        #     ),
        #     {
        #         lgc.Alias("G"): FinchJLTensor(
        #             jl.Tensor(
        #                 jl.Dense(jl.Dense(jl.Element(1))),
        #                 np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]]),
        #             )
        #         ),
        #     },
        # ),
    ],
)
def test_schedule(lgc_ast, bindings):
    scheduler = COMPILE_GLAM
    res: tuple[lgc.LogicNode, AssemblyLibrary, dict[lgc.Alias, FinchJLTensor]] = scheduler(lgc_ast, bindings)
    print(res)
