import pytest
import operator
from finchlite.algebra import overwrite, promote_min

from glam.frontend.parser import GlamParser
from glam.stages.preprocess import construct_basic_blocks, perform_liveness_analysis
from glam.frontend.nodes import (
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
    EinsumBasicBlock,
)


@pytest.mark.parametrize(
    "prgm, expected_ir",
    [
        # Test 1: Verifies that contents of a loop are grouped into an EinsumBasicBlock.
        (
            """
            function prgm1(G,n)
                while n[] > 0
                    G[i,j] min= G[i,k] + G[k,j]
                    n[] = n[] - 1
                end
                return G
            end
            """,
            Function(
                Literal("prgm1"),
                (Alias("G"), Alias("n")),
                Body(
                    (
                        Loop(
                            Call(
                                Literal(operator.gt),
                                (
                                    Access(Alias("n"), ()),
                                    Literal(0),
                                ),
                            ),
                            (
                                EinsumBasicBlock(
                                    (
                                        Einsum(
                                            Literal(promote_min),
                                            False,
                                            Alias("G"),
                                            (Index("i"), Index("j")),
                                            Call(
                                                Literal(operator.add),
                                                (
                                                    Access(
                                                        Alias("G"),
                                                        (Index("i"), Index("k")),
                                                    ),
                                                    Access(
                                                        Alias("G"),
                                                        (Index("k"), Index("j")),
                                                    ),
                                                ),
                                            ),
                                        ),
                                        Einsum(
                                            Literal(overwrite),
                                            False,
                                            Alias("n"),
                                            (),
                                            Call(
                                                Literal(operator.sub),
                                                (
                                                    Access(Alias("n"), ()),
                                                    Literal(1),
                                                ),
                                            ),
                                        ),
                                    )
                                ),
                            ),
                        ),
                        Produces((Alias("G"),)),
                    )
                ),
            ),
        ),
        # Test 2: Verifies that Einsum statements before and after a loop are also grouped into EinsumBasicBlocks.
        (
            """
            function prgm1(n)
                n[] = n[] - 1
                while n[] > 0
                    n[] = n[] - 1
                end
                n[] = n[] - 1
                return n
            end
            """,
            Function(
                Literal("prgm1"),
                (Alias("n"),),
                Body(
                    (
                        EinsumBasicBlock(
                            (
                                Einsum(
                                    Literal(overwrite),
                                    False,
                                    Alias("n"),
                                    (),
                                    Call(
                                        Literal(operator.sub),
                                        (
                                            Access(Alias("n"), ()),
                                            Literal(1),
                                        ),
                                    ),
                                ),
                            )
                        ),
                        Loop(
                            Call(
                                Literal(operator.gt),
                                (
                                    Access(Alias("n"), ()),
                                    Literal(0),
                                ),
                            ),
                            (
                                EinsumBasicBlock(
                                    (
                                        Einsum(
                                            Literal(overwrite),
                                            False,
                                            Alias("n"),
                                            (),
                                            Call(
                                                Literal(operator.sub),
                                                (
                                                    Access(Alias("n"), ()),
                                                    Literal(1),
                                                ),
                                            ),
                                        ),
                                    )
                                ),
                            ),
                        ),
                        EinsumBasicBlock(
                            (
                                Einsum(
                                    Literal(overwrite),
                                    False,
                                    Alias("n"),
                                    (),
                                    Call(
                                        Literal(operator.sub),
                                        (
                                            Access(Alias("n"), ()),
                                            Literal(1),
                                        ),
                                    ),
                                ),
                            )
                        ),
                        Produces((Alias("n"),)),
                    )
                ),
            ),
        ),
        # Test 3: Verifies the case when there are nested loops.
        (
            """
            function prgm1(n)
                while n[] > 0
                    n[] = n[] - 1
                    while n[] > 0
                        n[] = n[] - 1
                    end
                end
                return n
            end
            """,
            Function(
                Literal("prgm1"),
                (Alias("n"),),
                Body(
                    (
                        Loop(
                            Call(
                                Literal(operator.gt),
                                (
                                    Access(Alias("n"), ()),
                                    Literal(0),
                                ),
                            ),
                            (
                                EinsumBasicBlock(
                                    (
                                        Einsum(
                                            Literal(overwrite),
                                            False,
                                            Alias("n"),
                                            (),
                                            Call(
                                                Literal(operator.sub),
                                                (
                                                    Access(Alias("n"), ()),
                                                    Literal(1),
                                                ),
                                            ),
                                        ),
                                    )
                                ),
                                Loop(
                                    Call(
                                        Literal(operator.gt),
                                        (
                                            Access(Alias("n"), ()),
                                            Literal(0),
                                        ),
                                    ),
                                    (
                                        EinsumBasicBlock(
                                            (
                                                Einsum(
                                                    Literal(overwrite),
                                                    False,
                                                    Alias("n"),
                                                    (),
                                                    Call(
                                                        Literal(operator.sub),
                                                        (
                                                            Access(Alias("n"), ()),
                                                            Literal(1),
                                                        ),
                                                    ),
                                                ),
                                            )
                                        ),
                                    ),
                                ),
                            ),
                        ),
                        Produces((Alias("n"),)),
                    )
                ),
            ),
        ),
    ],
)
def test_ast_creation(prgm, expected_ir):
    parser = GlamParser()
    ast = parser.parse_glam(prgm)
    assert expected_ir == construct_basic_blocks(ast)


@pytest.mark.parametrize(
    "prgm, expected_live_out_sets",
    [
        (
            """
            function prgm1(A, B, C, n)
                A[i] = A[i] + 10
                B[i] = A[i] + 10    
                while n[] > 0
                    C[i] += B[i] + 10
                    n[] = n[] - 1
                end
                return C
            end
            """,
            [{"B", "n"}, {"B", "n"}, {"B", "C", "n"}, set()],
        ),
        (
            """
            function prgm1(A, B, C, n)
                A[i] = A[i] + 10
                B[i] = A[i] + 10    
                while n[] > 0
                    C[i] +=: B[i] + 10
                    n[] = n[] - 1
                end
                return C
            end
            """,
            [{"B", "C", "n"}, {"B", "C", "n"}, {"B", "C", "n"}, set()],
        ),
    ],
)
def test_liveness_analysis(prgm, expected_live_out_sets):
    parser = GlamParser()
    glam_ir = parser.parse_glam(prgm)
    glam_ir = construct_basic_blocks(glam_ir)
    cfg_nodes_list = perform_liveness_analysis(glam_ir)
    assert [bb.live_out for bb in cfg_nodes_list] == expected_live_out_sets
