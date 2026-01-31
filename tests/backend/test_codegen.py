import pytest
from glam.nodes import (
    GlamBufferReset,
    GlamMaskedEinsum,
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
    G_2 = copyto!(similar(G),G)
    t_2 = copyto!(similar(t),t)
    @finch begin
        t[] = 0
    end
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
        (
            GlamFunction(
                name=Alias("floyd_warshall"),
                args=(
                    Alias("G"),
                    Alias("n"),
                    Alias("t"),
                    Alias("active_sum"),
                    Alias("G_prev_2"),
                    Alias("G_active_2"),
                ),
                body=GlamBody(
                    bodies=(
                        GlamEinsum(
                            op=Literal("overwrite"),
                            tns=Alias("t"),
                            idxs=(),
                            arg=Literal(0),
                        ),
                        GlamEinsum(
                            op=Literal("overwrite"),
                            tns=Alias("active_sum"),
                            idxs=(),
                            arg=Literal(1),
                        ),
                        GlamEinsum(
                            op=Literal("overwrite"),
                            tns=Alias("G_active_2"),
                            idxs=(Index("i_0"), Index("i_1")),
                            arg=Literal("true"),
                        ),
                        GlamLoop(
                            cond=Call(
                                op=Literal("&&"),
                                args=(
                                    Call(
                                        op=Literal("<"),
                                        args=(
                                            Access(tns=Alias("t"), idxs=()),
                                            Access(tns=Alias("n"), idxs=()),
                                        ),
                                    ),
                                    Call(
                                        op=Literal(">"),
                                        args=(
                                            Access(tns=Alias("active_sum"), idxs=()),
                                            Literal(0),
                                        ),
                                    ),
                                ),
                            ),
                            bodies=(
                                GlamMaskedEinsum(
                                    op=Literal("overwrite"),
                                    tns=Alias("G_prev_2"),
                                    idxs=(Index("i_0"), Index("i_1")),
                                    arg=Access(
                                        tns=Alias("G"),
                                        idxs=(Index("i_0"), Index("i_1")),
                                    ),
                                    mask=Access(
                                        tns=Alias("G_active_2"),
                                        idxs=(Index("i_0"), Index("i_1")),
                                    ),
                                    double_buffer=None,
                                ),
                                GlamMaskedEinsum(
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
                                    mask=Call(
                                        op=Literal("||"),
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
                                    double_buffer=Alias("G_prev_2"),
                                ),
                                GlamBufferReset(Alias("G_active_2"), Literal("false")),
                                GlamEinsum(
                                    op=Literal("overwrite"),
                                    tns=Alias("G_active_2"),
                                    idxs=(Index("i_0"), Index("i_1")),
                                    arg=Call(
                                        Literal("!="),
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
                                GlamBufferReset(
                                    tns=Alias("active_sum"),
                                    val=Literal(0),
                                ),
                                GlamEinsum(
                                    op=Literal("+"),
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
            """function floyd_warshall(G,n,t,active_sum,G_prev_2,G_active_2)
    t_2 = copyto!(similar(t),t)
    @finch begin
        t[] = 0
    end
    @finch begin
        active_sum[] = 1
    end
    @finch begin
        for i_1 = _
            for i_0 = _
                G_active_2[i_0,i_1] = true
            end
        end
    end
    while t[] < n[] && active_sum[] > 0
        @finch begin
            for i_1 = _
                for i_0 = _
                    if G_active_2[i_0,i_1]
                        G_prev_2[i_0,i_1] = G[i_0,i_1]
                    end
                end
            end
        end
        @finch begin
            for j = _
                for k = _
                    for i = _
                        if G_active_2[i,k] || G_active_2[k,j]
                            G_prev_2[i,j] <<min>>= G[i,k] + G[k,j]
                        end
                    end
                end
            end
        end
        G, G_prev_2 = G_prev_2, G
        @finch G_active_2 .= false
        @finch begin
            for i_1 = _
                for i_0 = _
                    G_active_2[i_0,i_1] = G[i_0,i_1] != G_prev_2[i_0,i_1]
                end
            end
        end
        @finch begin
            t_2[] = t[] + 1
        end
        t, t_2 = t_2, t
        @finch active_sum .= 0
        @finch begin
            for i_1 = _
                for i_0 = _
                    active_sum[] += G_active_2[i_0,i_1]
                end
            end
        end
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
    for var in ["G", "n", "t", "active_sum", "G_prev_2", "G_active_2"]:
        namespace.freshen(var)

    backend = GlamLower(JuliaCodegen(), namespace)
    generated_code = backend.glam_lower(glam_ast)
    print(generated_code)
    assert generated_code == expected_out
