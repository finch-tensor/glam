import pytest
import operator
from finchlite.algebra import overwrite, promote_min

from glam.frontend.parser import GlamParser
from glam.stages.preprocess import group_einsum_basic_blocks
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
    assert expected_ir == group_einsum_basic_blocks(ast)
