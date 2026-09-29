import pytest
from lark.exceptions import UnexpectedInput

from finch.algebra import ffuncs
from glam.frontend.ir.parser import GlamParser
from glam.nodes import Break, Continue, Einsum, ForLoop, Function, IfElse, Return, While


def test_parser_builds_control_flow_nodes():
    program = GlamParser().parse_glam(
        """
        function relax(A, B, N)
            while A[] < N[]
                for i in N[]
                    if B[i] < A[i]
                        B[i] = A[i]
                        continue
                    else
                        break
                    end
                end
            end
            return B
        end
        """
    )

    assert isinstance(program, Function)
    while_loop, return_ = program.body.bodies
    assert isinstance(while_loop, While)
    assert isinstance(return_, Return)

    for_loop = while_loop.bodies[0]
    assert isinstance(for_loop, ForLoop)
    assert for_loop.index.name == "i"

    if_else = for_loop.bodies[0]
    assert isinstance(if_else, IfElse)
    einsum, continue_ = if_else.if_bodies
    assert isinstance(einsum, Einsum)
    assert einsum.op.val is ffuncs.overwrite
    assert isinstance(continue_, Continue)
    assert isinstance(if_else.else_bodies[0], Break)