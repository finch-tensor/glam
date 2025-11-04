import pytest
import operator
from finchlite.algebra import overwrite, promote_min
from glam import parse_glam, GlamBody, GlamEinsum, Literal, Alias, GlamLoop, Call, Access, Index, Produces

@pytest.mark.parametrize(
    "prgm, expected_ast",
    [
        (
            """
                t[] = 0
                while t[] < n[]
                    G[i,j] min= G[i,k] + G[k,j]
                    t[] += 1
                end
                return G
            """,
            GlamBody(
                bodies=(
                    GlamEinsum(Literal(overwrite), Alias('t'), (), Literal(0)), 
                    GlamLoop(
                        expr=Call(Literal(operator.lt), args=(Access(tns=Alias(name='t'), idxs=()), Access(tns=Alias(name='n'), idxs=()))), 
                        bodies=(
                            GlamEinsum(
                                Literal(promote_min), 
                                Alias(name='G'), 
                                (Index(name='i'), Index(name='j')), 
                                Call(
                                    Literal(operator.add), 
                                    (
                                        Access(tns=Alias(name='G'), idxs=(Index(name='i'), Index(name='k'))), 
                                        Access(tns=Alias(name='G'), idxs=(Index(name='k'), Index(name='j')))
                                    )
                                )
                            ), 
                            GlamEinsum(Literal(operator.add), Alias(name='t'), (), Literal(val=1))
                        )
                    ),
                    Produces(Alias(name='G'))
                )
            )
        )
    ]
)
def test_ast_creation(prgm, expected_ast):
    ast = parse_glam(prgm)
    assert ast == expected_ast