import pytest
import numpy as np

from glam.optimize import optimize
from glam.symbolic.environment import Namespace
from glam.nodes import (
    Function,
    Body,
    Einsum,
    Literal,
    Alias,
    Loop,
    Call,
    Access,
    Index,
    Produces,
)


@pytest.mark.parametrize(
    "input_ast, expected_opt_ast",
    [
        (
            Function(
                name=Alias("floyd_warshall"),
                args=(Alias("G"), Alias("N")),
                body=Body(
                    bodies=(
                        Einsum(
                            op=Literal("overwrite"),
                            tns=Alias("t"),
                            idxs=(),
                            arg=Literal(0),
                        ),
                        Loop(
                            cond=Call(
                                op=Literal("less"),
                                args=(
                                    Access(tns=Alias("t"), idxs=()),
                                    Access(tns=Alias("N"), idxs=()),
                                ),
                            ),
                            bodies=(
                                Einsum(
                                    op=Literal("min"),
                                    tns=Alias("G"),
                                    idxs=(Index("i"), Index("j")),
                                    arg=Call(
                                        op=Literal("add"),
                                        args=(
                                            Access(
                                                tns=Alias("G"),
                                                idxs=(Index("i"), Index("k")),
                                            ),
                                            Access(
                                                tns=Alias("G"),
                                                idxs=(Index("k"), Index("j")),
                                            ),
                                        ),
                                    ),
                                ),
                                Einsum(
                                    op=Literal("overwrite"),
                                    tns=Alias("t"),
                                    idxs=(),
                                    arg=Call(
                                        op=Literal("add"),
                                        args=(
                                            Access(tns=Alias("t"), idxs=()),
                                            Literal(1),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                        Produces((Alias("G"),)),
                    )
                ),
            ),
            Function(
                name=Alias("floyd_warshall"),
                args=(Alias("G"), Alias("N")),
                body=Body(
                    bodies=(
                        Einsum(
                            op=Literal("overwrite"),
                            tns=Alias("t"),
                            idxs=(),
                            arg=Literal(0),
                        ),
                        Einsum(
                            op=Literal("overwrite"),
                            tns=Alias("active_sum"),
                            idxs=(),
                            arg=Literal(1),
                        ),
                        Einsum(
                            op=Literal("overwrite"),
                            tns=Alias("G_prev_2"),
                            idxs=(Index("i_0"), Index("i_1")),
                            arg=Access(
                                tns=Alias("G"), idxs=(Index("i_0"), Index("i_1"))
                            ),
                        ),
                        Loop(
                            cond=Call(
                                op=Literal("bitwise_and"),
                                args=(
                                    Call(
                                        op=Literal("less"),
                                        args=(
                                            Access(tns=Alias("t"), idxs=()),
                                            Access(tns=Alias("N"), idxs=()),
                                        ),
                                    ),
                                    Call(
                                        op=Literal("greater"),
                                        args=(
                                            Access(tns=Alias("active_sum"), idxs=()),
                                            Literal(0),
                                        ),
                                    ),
                                ),
                            ),
                            bodies=(
                                Einsum(
                                    op=Literal("overwrite"),
                                    tns=Alias("G_active_2"),
                                    idxs=(Index("i_0"), Index("i_1")),
                                    arg=Call(
                                        Literal("not_equal"),
                                        (
                                            Access(
                                                tns=Alias("G"),
                                                idxs=(Index("i_0"), Index("i_1")),
                                            ),
                                            Access(
                                                tns=Alias("G_prev_2"),
                                                idxs=(Index("i_0"), Index("i_1")),
                                            ),
                                        ),
                                    ),
                                ),
                                Einsum(
                                    op=Literal("overwrite"),
                                    tns=Alias("G_prev_2"),
                                    idxs=(Index("i_0"), Index("i_1")),
                                    arg=Access(
                                        tns=Alias("G"),
                                        idxs=(Index("i_0"), Index("i_1")),
                                    ),
                                ),
                                Einsum(
                                    op=Literal("min"),
                                    tns=Alias("G"),
                                    idxs=(Index("i"), Index("j")),
                                    arg=Call(
                                        op=Literal("multiply"),
                                        args=(
                                            Call(
                                                op=Literal("logical_or"),
                                                args=(
                                                    Access(
                                                        tns=Alias("G_active_2"),
                                                        idxs=(Index("i"), Index("k")),
                                                    ),
                                                    Access(
                                                        tns=Alias("G_active_2"),
                                                        idxs=(Index("k"), Index("j")),
                                                    ),
                                                ),
                                            ),
                                            Call(
                                                op=Literal("add"),
                                                args=(
                                                    Access(
                                                        tns=Alias("G"),
                                                        idxs=(Index("i"), Index("k")),
                                                    ),
                                                    Access(
                                                        tns=Alias("G"),
                                                        idxs=(Index("k"), Index("j")),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                                Einsum(
                                    op=Literal("overwrite"),
                                    tns=Alias("t"),
                                    idxs=(),
                                    arg=Call(
                                        op=Literal("add"),
                                        args=(
                                            Access(tns=Alias("t"), idxs=()),
                                            Literal(1),
                                        ),
                                    ),
                                ),
                                Einsum(
                                    op=Literal("sum"),
                                    tns=Alias("active_sum"),
                                    idxs=(),
                                    arg=Access(
                                        tns=Alias("G_active_2"),
                                        idxs=(Index("i_0"), Index("i_1")),
                                    ),
                                ),
                            ),
                        ),
                        Produces((Alias("G"),)),
                    )
                ),
            ),
        )
    ],
)
def test_optimize(input_ast, expected_opt_ast):
    namespace = Namespace(input_ast, [arg.name for arg in input_ast.args])
    opt_ast = optimize(input_ast, namespace)
    assert opt_ast == expected_opt_ast
