import pytest
import operator
from finchlite.algebra import overwrite, promote_min

from glam.parser import GlamParser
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


@pytest.mark.parametrize(
    "input_prgm, expected_ast",
    [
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
            GlamFunction(
                Alias("prgm1"),
                (Alias("G"), Alias("n")),
                GlamBody(
                    (
                        GlamLoop(
                            Call(
                                Literal(operator.gt),
                                (
                                    Access(Alias("n"), ()),
                                    Literal(0),
                                ),
                            ),
                            (
                                GlamEinsum(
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
                                GlamEinsum(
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
                            ),
                        ),
                        Produces((Alias("G"),)),
                    )
                ),
            ),
        ),
        (
            """
            function prgm2(G,n)
                while n[] > 0
                    G[i,j] min=: G[i,k] + G[k,j]
                    n[] = n[] - 1
                end
                return G
            end
            """,
            GlamFunction(
                Alias("prgm2"),
                (Alias("G"), Alias("n")),
                GlamBody(
                    (
                        GlamLoop(
                            Call(
                                Literal(operator.gt),
                                (
                                    Access(Alias("n"), ()),
                                    Literal(0),
                                ),
                            ),
                            (
                                GlamEinsum(
                                    Literal(promote_min),
                                    True,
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
                                GlamEinsum(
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
                            ),
                        ),
                        Produces((Alias("G"),)),
                    )
                ),
            ),
        ),
    ],
)
def test_ast_creation(input_prgm, expected_ast):
    parser = GlamParser()
    ast = parser.parse_glam(input_prgm)
    assert ast == expected_ast
