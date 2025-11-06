import pytest
import numpy as np
import operator
from finchlite.algebra import overwrite, promote_min
from glam import (
    parse_glam, 
    GlamBody, 
    GlamEinsum, 
    Literal, 
    Alias, 
    GlamLoop, 
    Call, 
    Access, 
    Index, 
    Produces
)

@pytest.mark.parametrize(
    "input_prgm, expected_ast",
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
                    GlamEinsum(op=Literal(overwrite), tns=Alias('t'), idxs=(), arg=Literal(np.int64(0))), 
                    GlamLoop(
                        cond=Call(op=Literal(operator.lt), args=(Access(tns=Alias('t'), idxs=()), Access(tns=Alias('n'), idxs=()))),
                        delta_update=(), 
                        bodies=(
                            GlamEinsum(
                                op=Literal(promote_min), 
                                tns=Alias('G'), 
                                idxs=(Index('i'), Index('j')), 
                                arg=Call(
                                    op=Literal(operator.add), 
                                    args=(
                                        Access(tns=Alias('G'), idxs=(Index('i'), Index('k'))), 
                                        Access(tns=Alias('G'), idxs=(Index('k'), Index('j')))
                                    )
                                )
                            ), 
                            GlamEinsum(op=Literal(operator.add), tns=Alias('t'), idxs=(), arg=Literal(np.int64(1))),
                        )
                    ),
                    Produces(Alias('G'))
                )
            )
        )
    ]
)
def test_ast_creation(input_prgm, expected_ast):
    ast = parse_glam(input_prgm)
    assert ast == expected_ast