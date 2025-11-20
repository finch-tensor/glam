import pytest
from glam.nodes import (
    GlamFunction,
    GlamBody,
    GlamEinsum,
    Literal,
    Alias,
    GlamLoop,
    Call,
    Access,
    Index,
    Produces,
)
from glam.backend.lower import GlamLower
from glam.backend.codegen import PythonCodegen


@pytest.mark.parametrize(
    "glam_ast, expected_out",
    [
        (
            GlamFunction(
                name=Alias("floyd_warshall"),
                args=(Alias("G"), Alias("n")),
                body=GlamBody(
                    bodies=(
                        GlamEinsum(
                            op=Literal("overwrite"),
                            tns=Alias("t"),
                            idxs=(),
                            arg=Literal(0),
                        ),
                        GlamLoop(
                            cond=Call(
                                op=Literal("less"),
                                args=(
                                    Access(tns=Alias("t"), idxs=()),
                                    Access(tns=Alias("n"), idxs=()),
                                ),
                            ),
                            bodies=(
                                GlamEinsum(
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
                                GlamEinsum(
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
            """def floyd_warshall(xp,G,n):
    t = 0
    while xp.less(t,n):
        G = xp.lazy(G)
        G = xp.compute(xp.permute_dims(xp.min(xp.add(xp.expand_dims(xp.permute_dims(G, [0, 1]), [1]),xp.expand_dims(xp.permute_dims(G, [1, 0]), [0])), axis=(2,)), [0, 1]))
        t = xp.add(t,1)
    return G""",
        ),
        (
            GlamFunction(
                name=Alias("bellman_ford"),
                args=(Alias("G"), Alias("n")),
                body=GlamBody(
                    bodies=(
                        GlamEinsum(
                            op=Literal("overwrite"),
                            tns=Alias("t"),
                            idxs=(),
                            arg=Literal(0),
                        ),
                        GlamLoop(
                            cond=Call(
                                op=Literal("less"),
                                args=(
                                    Access(tns=Alias("t"), idxs=()),
                                    Access(tns=Alias("N"), idxs=()),
                                ),
                            ),
                            bodies=(
                                GlamEinsum(
                                    op=Literal("min"),
                                    tns=Alias("G"),
                                    idxs=(Index("j"),),
                                    arg=Call(
                                        op=Literal("add"),
                                        args=(
                                            Access(
                                                tns=Alias("G"),
                                                idxs=(Index("i"),),
                                            ),
                                            Access(
                                                tns=Alias("A"),
                                                idxs=(Index("i"), Index("j")),
                                            ),
                                        ),
                                    ),
                                ),
                                GlamEinsum(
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
                        Produces((Alias("D"),)),
                    ),
                ),
            ),
            """def bellman_ford(xp,G,n):
    t = 0
    while xp.less(t,N):
        G = xp.lazy(G)
        G = xp.compute(xp.permute_dims(xp.min(xp.add(xp.expand_dims(xp.permute_dims(G, [0]), [1]),xp.expand_dims(xp.permute_dims(A, [0, 1]), [])), axis=(0,)), [0]))
        t = xp.add(t,1)
    return D""",
        ),
    ],
)
def test_codegen(glam_ast, expected_out):
    backend = GlamLower(PythonCodegen())
    generated_code = backend.glam_lower(glam_ast)
    assert generated_code == expected_out
