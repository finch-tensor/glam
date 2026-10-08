from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser, glam_operations
from glam.ir.core_nodes import Access, Break, Call, Continue, Einsum, IfElse, While
from glam.passes.core_analyze.unique_statement_check import UniqueStatementCheck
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


def test_eager_expr_hoisting_hoists_nested_arange_using_the_consuming_einsum_indices():
    function = GlamParser().parse_glam(
        """
        function initialize(D, n, source)
            D[i] = where(equal(arange(n[]), source[]), 0.0, D[i])
            return D
        end
        """
    )

    normalized = EagerExprHoisting().run(function, PassContext())
    eager, initialize, _ = normalized.body.bodies

    assert isinstance(eager, Einsum)
    assert eager.op.val is ffuncs.overwrite
    assert tuple(index.name for index in eager.idxs) == ("i",)
    assert isinstance(eager.arg, Call)
    assert eager.arg.op.val is glam_operations["arange"]

    assert isinstance(initialize, Einsum)
    assert isinstance(initialize.arg, Call)
    equal, _, _ = initialize.arg.args
    assert isinstance(equal, Call)
    eager_access, _ = equal.args
    assert isinstance(eager_access, Access)
    assert eager_access.tns == eager.tns
    assert tuple(index.name for index in eager_access.idxs) == ("i",)


def test_eager_expr_hoisting_hoists_nested_eager_calls_inside_loop_bodies():
    function = GlamParser().parse_glam(
        """
        function initialize(D, n, source, t)
            while t[] < n[]
                D[i] = where(equal(arange(n[]), source[]), 0.0, D[i])
                t[] = t[] + 1
            end
            return D
        end
        """
    )

    normalized = EagerExprHoisting().run(function, PassContext())
    _, loop, _ = normalized.body.bodies

    assert isinstance(loop, While)
    eager, initialize, increment, _ = loop.bodies
    assert isinstance(eager, Einsum)
    assert eager.arg.op.val is glam_operations["arange"]
    assert isinstance(initialize, Einsum)
    assert isinstance(increment, Einsum)


def test_eager_expr_hoisting_recomputes_eager_condition_calls_on_continue():
    function = GlamParser().parse_glam(
        """
        function f(n, t)
            while equal(arange(n[]), t[])
                continue
            end
            return t
        end
        """
    )

    normalized = EagerExprHoisting().run(function, PassContext())
    eager, condition, loop, _ = normalized.body.bodies

    assert isinstance(eager, Einsum)
    assert eager.arg.op.val is glam_operations["arange"]
    assert isinstance(loop, While)
    recompute_eager, recompute_condition, continue_ = loop.bodies
    assert recompute_eager.tns == eager.tns
    assert recompute_eager is not eager
    assert recompute_condition.tns == condition.tns
    assert isinstance(continue_, Continue)


def test_eager_expr_hoisting_recomputes_eager_conditions_with_distinct_statements():
    function = GlamParser().parse_glam(
        """
        function f(n)
            t[] = 0
            while t[] < full(n[], 3)
                t[] = t[] + 1
            end
            return t
        end
        """
    )

    normalized = EagerExprHoisting().run(function, PassContext())
    UniqueStatementCheck().run(normalized, PassContext())

    _, eager, _, loop, _ = normalized.body.bodies
    _, recompute_eager, _ = loop.bodies
    assert recompute_eager == eager
    assert recompute_eager is not eager
