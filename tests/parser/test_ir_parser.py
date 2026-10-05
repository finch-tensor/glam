import pytest
from lark.exceptions import UnexpectedInput

from finch.algebra import ffuncs
from glam.frontend.lark.parser import GlamParser, glam_operations
from glam.ir.glam_nodes import Break, Call, Continue, Einsum, ForLoop, Function, IfElse, Return, While
from glam.ir.glam_op import arange, full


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


def test_parser_builds_bellman_ford_ir():
    program = GlamParser().parse_glam(
        """
        function bellman_ford_standard(G, n, max_iter, source)
            D[i] = full(n[], Inf)
            D[i] = where(equal(arange(n[]), source[]), 0.0, D[i])
            t[] = 0
            while t[] < max_iter[]
                D[j] min= D[i] + G[i, j]
                t[] = t[] + 1
            end
            return D
        end
        """
    )

    initialize_d, initialize_source, initialize_t, while_loop, return_ = program.body.bodies
    assert isinstance(initialize_d, Einsum)
    assert initialize_d.tns.name == "D"
    assert isinstance(initialize_source, Einsum)
    assert initialize_source.tns.name == "D"
    assert isinstance(initialize_t, Einsum)
    assert initialize_t.tns.name == "t"
    assert isinstance(while_loop, While)
    assert isinstance(return_, Return)

    relax, increment_t = while_loop.bodies
    assert isinstance(relax, Einsum)
    assert relax.tns.name == "D"
    assert tuple(index.name for index in relax.idxs) == ("j",)
    assert relax.op.val is ffuncs.min
    assert isinstance(increment_t, Einsum)
    assert increment_t.tns.name == "t"


def test_parser_uses_finch_operators_for_equal_and_where_calls():
    program = GlamParser().parse_glam(
        """
        function select(A, B)
            C[i] = where(equal(A[i], B[i]), A[i], B[i])
            return C
        end
        """
    )

    select, _ = program.body.bodies
    assert isinstance(select, Einsum)
    assert isinstance(select.arg, Call)
    assert select.arg.op.val is ffuncs.where
    equal, _, _ = select.arg.args
    assert isinstance(equal, Call)
    assert equal.op.val is ffuncs.equal


def test_parser_uses_defined_operations_for_tensor_constructors():
    program = GlamParser().parse_glam(
        """
        function initialize(n)
            values[i] = full(n[], 0.0)
            indices[i] = arange(n[])
            return values
        end
        """
    )

    full_assignment, arange_assignment, _ = program.body.bodies
    assert full_assignment.arg.op.val is glam_operations["full"]
    assert arange_assignment.arg.op.val is glam_operations["arange"]
    assert full_assignment.arg.op.val is full
    assert arange_assignment.arg.op.val is arange
