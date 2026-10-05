from glam.frontend.lark.parser import GlamParser
from glam.ir.glam_nodes import Access, Break, Call, Continue, Einsum, IfElse, While
from glam.passes.core_normalize.eager_expr_hoisting import EagerExprHoisting
from glam.passes.passes import PassContext


def test_eager_expr_hoisting_materializes_if_and_while_conditions():
    function = GlamParser().parse_glam(
        """
        function f(A, N)
            while A[] < N[]
                if A[] < N[]
                    continue
                else
                    break
                end
            end
            return A
        end
        """
    )

    extracted = EagerExprHoisting().run(function, PassContext())

    initial_condition, while_loop, _ = extracted.body.bodies
    assert isinstance(initial_condition, Einsum)
    assert isinstance(while_loop, While)
    assert isinstance(while_loop.cond, Access)
    assert initial_condition.tns == while_loop.cond.tns

    if_condition, if_else = while_loop.bodies
    assert isinstance(if_condition, Einsum)
    assert isinstance(if_else, IfElse)
    assert isinstance(if_else.cond, Access)
    assert if_condition.tns == if_else.cond.tns

    continue_condition, continue_ = if_else.if_bodies
    assert isinstance(continue_condition, Einsum)
    assert isinstance(continue_, Continue)
    assert continue_condition.tns == while_loop.cond.tns
    assert isinstance(if_else.else_bodies[0], Break)


def test_eager_expr_hoisting_refreshes_while_condition_on_back_edges():
    function = GlamParser().parse_glam(
        """
        function f(A, N)
            while A[] < N[]
                A[] = A[] + 1
            end
            return A
        end
        """
    )

    extracted = EagerExprHoisting().run(function, PassContext())
    initial_condition, while_loop, _ = extracted.body.bodies
    assert isinstance(initial_condition, Einsum)
    assert isinstance(while_loop, While)
    assert isinstance(while_loop.bodies[-1], Einsum)
    assert while_loop.bodies[-1].tns == initial_condition.tns


def test_eager_expr_hoisting_materializes_expression_arguments_to_eager_ops():
    function = GlamParser().parse_glam(
        """
        function f(n, step)
            values[i] = arange(n[] + step[])
            return values
        end
        """
    )

    hoisted = EagerExprHoisting().run(function, PassContext())
    eager_arg, arange, _ = hoisted.body.bodies

    assert isinstance(eager_arg, Einsum)
    assert eager_arg.idxs == ()
    assert isinstance(eager_arg.arg, Call)
    assert isinstance(arange, Einsum)
    assert isinstance(arange.arg, Call)
    (argument,) = arange.arg.args
    assert isinstance(argument, Access)
    assert argument.tns == eager_arg.tns
    assert argument.idxs == ()
