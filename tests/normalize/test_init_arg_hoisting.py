import numpy as np
from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import (
    Access,
    Alias,
    Break,
    Call,
    Continue,
    Einsum,
    IfElse,
    Initialize,
    Literal,
    Size,
    TensorFormat,
    While,
)
from glam.passes.core_normalize.init_arg_hoisting import InitArgHoisting
from glam.passes.passes import GlamPassContext

BOOL_SCALAR = TensorFormat((), Literal(np.False_))


def _hoist(program: str):
    function = GlamParser().parse_glam(program)
    return InitArgHoisting().run(function, GlamPassContext(function))


def test_init_arg_hoisting_materializes_if_and_while_conditions():
    hoisted = _hoist(
        """
        function f(A: Scalar(0), N: Scalar(0))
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

    initialize, initial_condition, while_loop, _ = hoisted.body.bodies
    assert isinstance(while_loop, While)
    assert isinstance(while_loop.cond, Access)
    assert initialize == Initialize(while_loop.cond.tns, BOOL_SCALAR, ())
    assert isinstance(initial_condition, Einsum)
    assert initial_condition.tns == while_loop.cond.tns

    if_initialize, if_condition, if_else = while_loop.bodies
    assert isinstance(if_else, IfElse)
    assert isinstance(if_else.cond, Access)
    assert if_initialize == Initialize(if_else.cond.tns, BOOL_SCALAR, ())
    assert if_condition.tns == if_else.cond.tns

    # Continue recomputes the loop condition, without initializing it again.
    continue_condition, continue_ = if_else.if_bodies
    assert isinstance(continue_condition, Einsum)
    assert isinstance(continue_, Continue)
    assert continue_condition.tns == while_loop.cond.tns
    assert isinstance(if_else.else_bodies[0], Break)


def test_init_arg_hoisting_refreshes_while_condition_on_back_edges():
    hoisted = _hoist(
        """
        function f(A: Scalar(0), N: Scalar(0))
            while A[] < N[]
                A[] = A[] + 1
            end
            return A
        end
        """
    )

    _, initial_condition, while_loop, _ = hoisted.body.bodies
    increment, recompute = while_loop.bodies
    assert isinstance(increment, Einsum)
    assert recompute == initial_condition
    assert recompute is not initial_condition


def test_init_arg_hoisting_assigns_expression_shape_args_to_scalars():
    hoisted = _hoist(
        """
        function f(n: Scalar(0), step: Scalar(0))
            values = Tensor(Dense(Element(0)), n[] + step[])
            return values
        end
        """
    )

    initialize_arg, assign_arg, initialize, _ = hoisted.body.bodies
    arg = initialize_arg.tns
    assert initialize_arg == Initialize(arg, TensorFormat((), Literal(np.int64(0))), ())
    assert assign_arg.op.val is ffuncs.overwrite
    assert assign_arg.tns == arg
    assert assign_arg.idxs == ()
    assert isinstance(assign_arg.arg, Call)
    assert initialize.tns == Alias("values")
    assert initialize.args == (Access(arg, ()),)


def test_init_arg_hoisting_keeps_literal_scalar_and_size_args():
    program = """
        function f(n: Scalar(0), G: Tensor(Dense(Dense(Element(0.0)))))
            A = Tensor(Dense(Dense(Dense(Element(0)))), 3, n[], size(G, 1))
            return A
        end
        """
    hoisted = _hoist(program)

    initialize, _ = hoisted.body.bodies
    assert initialize.args == (
        Literal(3),
        Access(Alias("n"), ()),
        Size(Alias("G"), Literal(1)),
    )
