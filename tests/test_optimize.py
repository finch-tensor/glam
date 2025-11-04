import pytest
import operator
from finchlite.algebra import overwrite, promote_min
from glam import (
    insert_double_buffers,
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
    "input_ast, expected_opt_ast",
    [
        (
            GlamBody(
                bodies=(
                    GlamEinsum(op=Literal(overwrite), tns=Alias('t'), idxs=(), arg=Literal(0)), 
                    GlamLoop(
                        cond=Call(op=Literal(operator.lt), args=(Access(tns=Alias('t'), idxs=()), Access(tns=Alias('n'), idxs=()))), 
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
                            GlamEinsum(op=Literal(operator.add), tns=Alias('t'), idxs=(), arg=Literal(val=1)),
                        )
                    ),
                    Produces(Alias('G'))
                )
            ),
            GlamBody(
                bodies=(
                    GlamEinsum(op=Literal(overwrite), tns=Alias('t'), idxs=(), arg=Literal(0)), 
                    GlamLoop(
                        cond=Call(
                            op=Literal(operator.lt), 
                            args=(Access(tns=Alias('t'), idxs=()), Access(tns=Alias('n'), idxs=()))
                        ), 
                        bodies=(
                            GlamEinsum(
                                op=Literal(overwrite), 
                                tns=Alias('G_next'), 
                                idxs=(Index('i'), Index('j')), 
                                arg=Access(tns=Alias('G'), idxs=(Index('i'), Index('j')))
                            ), 
                            GlamEinsum(
                                op=Literal(promote_min), 
                                tns=Alias('G_next'), 
                                idxs=(Index('i'), Index('j')), 
                                arg=Call(
                                    op=Literal(operator.add), 
                                    args=(
                                        Access(tns=Alias('G'), idxs=(Index('i'), Index('k'))), 
                                        Access(tns=Alias('G'), idxs=(Index('k'), Index('j')))
                                    )
                                )
                            ),
                            Call(op=Literal("swap"), args=(Alias('G_next'), Alias('G'))),
                            GlamEinsum(op=Literal(operator.add), tns=Alias('t'), idxs=(), arg=Literal(val=1)),
                        )
                    ),
                    Produces(Alias('G'))
                )
            )
        )
    ]
)
def test_insert_double_buffer(input_ast, expected_opt_ast):
    opt_ast = insert_double_buffers(input_ast)
    assert opt_ast == expected_opt_ast