import numpy as np
from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser
from glam.ir.formats import fiber_ftype
from glam.ir.core_nodes import (
    Access,
    Alias,
    Break,
    Call,
    Continue,
    Einsum,
    IfElse,
    Literal,
    While,
)
from glam.passes.core_normalize.init_arg_hoisting import InitArgHoisting
from glam.passes.passes import GlamPassContext
from finch.compile import size


def _hoist(program: str):
    """The hoisted function of program, and the formats of its aliases."""
    function, formats = GlamParser().parse_glam(program)
    context = GlamPassContext(function, formats)
    return InitArgHoisting().run(function, context), context.formats


def test_init_arg_hoisting_materializes_if_and_while_conditions():
    hoisted, formats = _hoist(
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

        A = Tensor(Element(0))
        N = Tensor(Element(0))
        """
    )

    # Conditions are scalars, which their assignments define.
    initial_condition, while_loop, _ = hoisted.body.bodies
    assert isinstance(while_loop, While)
    assert isinstance(while_loop.cond, Access)
    assert isinstance(initial_condition, Einsum)
    assert initial_condition.tns == while_loop.cond.tns

    if_condition, if_else = while_loop.bodies
    assert isinstance(if_else, IfElse)
    assert isinstance(if_else.cond, Access)
    assert if_condition.tns == if_else.cond.tns

    # Continue recomputes the loop condition.
    continue_condition, continue_ = if_else.if_bodies
    assert isinstance(continue_condition, Einsum)
    assert isinstance(continue_, Continue)
    assert continue_condition.tns == while_loop.cond.tns
    assert isinstance(if_else.else_bodies[0], Break)


def test_init_arg_hoisting_refreshes_while_condition_on_back_edges():
    hoisted, _ = _hoist(
        """
        function f(A, N)
            while A[] < N[]
                A[] = A[] + 1
            end
            return A
        end

        A = Tensor(Element(0))
        N = Tensor(Element(0))
        """
    )

    initial_condition, while_loop, _ = hoisted.body.bodies
    increment, recompute = while_loop.bodies
    assert isinstance(increment, Einsum)
    assert recompute == initial_condition
    assert recompute is not initial_condition


def test_init_arg_hoisting_assigns_expression_shape_args_to_scalars():
    hoisted, formats = _hoist(
        """
        function f(n, step)
            values = Tensor(n[] + step[])
            return values
        end

        n = Tensor(Element(0))
        step = Tensor(Element(0))
        values = Tensor(Dense(Element(0)))
        """
    )

    assign_arg, initialize, _ = hoisted.body.bodies
    arg = assign_arg.tns
    assert assign_arg.op.val is ffuncs.overwrite
    assert assign_arg.idxs == ()
    assert isinstance(assign_arg.arg, Call)
    assert initialize.tns == Alias("values")
    assert initialize.args == (Access(arg, ()),)


def test_init_arg_hoisting_keeps_literal_and_scalar_args():
    program = """
        function f(n)
            A = Tensor(3, n[])
            return A
        end

        n = Tensor(Element(0))
        A = Tensor(Dense(Dense(Element(0))))
        """
    hoisted, formats = _hoist(program)

    initialize, _ = hoisted.body.bodies
    assert initialize.args == (Literal(3), Access(Alias("n"), ()))
    # No aliases were added.
    assert formats == GlamParser().parse_glam(program)[1]


def test_init_arg_hoisting_assigns_sizes_to_scalars():
    hoisted, _ = _hoist(
        """
        function f(G)
            A = Tensor(size(G, 1))
            return A
        end

        G = Tensor(Dense(Dense(Element(0.0))))
        A = Tensor(Dense(Element(0)))
        """
    )

    assign_arg, initialize, _ = hoisted.body.bodies
    assert assign_arg.arg == Call(Literal(size), (Alias("G"), Literal(1)))
    assert initialize.args == (Access(assign_arg.tns, ()),)


def test_init_arg_hoisting_records_the_formats_of_new_scalars():
    hoisted, formats = _hoist(
        """
        function f(n, x)
            values = Tensor(n[] + 1)
            if x[] < 0.5
                values[0] = 1
            end
            return values
        end

        n = Tensor(Element(0))
        x = Tensor(Element(0.0))
        values = Tensor(Dense(Element(0)))
        """
    )

    assign_arg, _, assign_condition, _, _ = hoisted.body.bodies
    assert formats[assign_arg.tns] == fiber_ftype((), np.int64(0))
    assert formats[assign_condition.tns] == fiber_ftype((), np.bool_(False))
