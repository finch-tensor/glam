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
from glam.backend.codegen import JuliaCodegen
from glam.symbolic.environment import Namespace


@pytest.mark.parametrize(
    "glam_ast, expected_out",
    [
        (
            GlamFunction(
                name=Alias("floyd_warshall"),
                args=(Alias("G"), Alias("n"), Alias("t")),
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
                                op=Literal("<"),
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
                                        op=Literal("+"),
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
                                        op=Literal("+"),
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
            # TODO: t should not be an argument
            """function floyd_warshall(G,n,t)
    t_2 = copyto!(similar(t),t)
    G_2 = copyto!(similar(G),G)
    @finch begin
        t_2[] = 0
    end
    t, t_2 = t_2, t
    while t[] < n[]
        @finch begin
            for j = _
                for k = _
                    for i = _
                        G_2[i,j] <<min>>= G[i,k] + G[k,j]
                    end
                end
            end
        end
        G, G_2 = G_2, G
        @finch begin
            t_2[] = t[] + 1
        end
        t, t_2 = t_2, t
    end
    return G
end""",
        ),
        #     (
        #         GlamFunction(
        #             name=Alias("bellman_ford"),
        #             args=(Alias("G"), Alias("D"), Alias("n")),
        #             body=GlamBody(
        #                 bodies=(
        #                     GlamEinsum(
        #                         op=Literal("overwrite"),
        #                         tns=Alias("t"),
        #                         idxs=(),
        #                         arg=Literal(0),
        #                     ),
        #                     GlamLoop(
        #                         cond=Call(
        #                             op=Literal("less"),
        #                             args=(
        #                                 Access(tns=Alias("t"), idxs=()),
        #                                 Access(tns=Alias("n"), idxs=()),
        #                             ),
        #                         ),
        #                         bodies=(
        #                             GlamEinsum(
        #                                 op=Literal("min"),
        #                                 tns=Alias("D"),
        #                                 idxs=(Index("j"),),
        #                                 arg=Call(
        #                                     op=Literal("add"),
        #                                     args=(
        #                                         Access(
        #                                             tns=Alias("D"),
        #                                             idxs=(Index("i"),),
        #                                         ),
        #                                         Access(
        #                                             tns=Alias("G"),
        #                                             idxs=(Index("i"), Index("j")),
        #                                         ),
        #                                     ),
        #                                 ),
        #                             ),
        #                             GlamEinsum(
        #                                 op=Literal("overwrite"),
        #                                 tns=Alias("t"),
        #                                 idxs=(),
        #                                 arg=Call(
        #                                     op=Literal("add"),
        #                                     args=(
        #                                         Access(tns=Alias("t"), idxs=()),
        #                                         Literal(1),
        #                                     ),
        #                                 ),
        #                             ),
        #                         ),
        #                     ),
        #                     Produces((Alias("D"),)),
        #                 ),
        #             ),
        #         ),
        #         """def bellman_ford(xp,G,D,n):
        # t = 0
        # while xp.less(t,n):
        #     D = xp.min(xp.add(xp.expand_dims(xp.permute_dims(xp.lazy(D), [0]), [1]),xp.expand_dims(xp.permute_dims(xp.lazy(G), [0, 1]), [])), axis=(0,))
        #     t = xp.add(t,1)
        # return xp.compute(D)""",
        #     ),
    ],
)
def test_codegen(glam_ast, expected_out):
    namespace = Namespace()
    for var in ["G", "n", "t"]:
        namespace.freshen(var)

    backend = GlamLower(JuliaCodegen(), namespace)
    generated_code = backend.glam_lower(glam_ast)
    # print(generated_code)
    assert generated_code == expected_out
