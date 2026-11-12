import numpy as np
from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser
from glam.ir.formats import fiber_ftype
from glam.ir.core_nodes import (
    Access,
    Alias,
    Break,
    PointwiseCall,
    FunctionCall,
    SIZE,
    Einsum,
    IfElse,
    Literal,
    While,
)
from glam.passes.core_normalize.scalar_expr_hoisting import ScalarExprHoisting
from glam.passes.passes import GlamPassContext


def _hoist(program: str):
    """The hoisted function of program, and the formats of its aliases."""
    function, formats = GlamParser().parse_glam(program)
    context = GlamPassContext(function, formats)
    return ScalarExprHoisting().run(function, context), context.formats


def test_scalar_expr_hoisting_materializes_if_and_while_conditions():
    hoisted, formats = _hoist(
        """
        function f(A, N)
            while A[] < N[]
                if A[] < N[]
                    A[] = A[] + 1
                else
                    break
                end
            end
            return A
        end

        A: Scalar(0)
        N: Scalar(0)
        """
    )

    # Conditions are scalars, which their assignments define.
    initial_condition, while_loop, _ = hoisted.body.bodies
    assert isinstance(while_loop, While)
    assert isinstance(while_loop.cond, Access)
    assert isinstance(initial_condition, Einsum)
    assert initial_condition.tns == while_loop.cond.tns

    if_condition, if_else, loop_condition = while_loop.bodies
    assert isinstance(if_else, IfElse)
    assert isinstance(if_else.cond, Access)
    assert if_condition.tns == if_else.cond.tns
    assert isinstance(if_else.else_bodies[0], Break)

    # The loop condition is recomputed on the back edge.
    assert isinstance(loop_condition, Einsum)
    assert loop_condition.tns == while_loop.cond.tns


def test_scalar_expr_hoisting_refreshes_while_condition_on_back_edges():
    hoisted, _ = _hoist(
        """
        function f(A, N)
            while A[] < N[]
                A[] = A[] + 1
            end
            return A
        end

        A: Scalar(0)
        N: Scalar(0)
        """
    )

    initial_condition, while_loop, _ = hoisted.body.bodies
    increment, recompute = while_loop.bodies
    assert isinstance(increment, Einsum)
    assert recompute == initial_condition
    assert recompute is not initial_condition


def test_scalar_expr_hoisting_assigns_expression_shape_args_to_scalars():
    hoisted, formats = _hoist(
        """
        function f(n, step)
            values = Tensor(n[] + step[])
            return values
        end

        n: Scalar(0)
        step: Scalar(0)
        values: Tensor(Dense(Element(0)))
        """
    )

    assign_arg, initialize, _ = hoisted.body.bodies
    arg = assign_arg.tns
    assert assign_arg.op.val is ffuncs.overwrite
    assert assign_arg.idxs == ()
    assert isinstance(assign_arg.arg, PointwiseCall)
    assert initialize.tns == Alias("values")
    assert initialize.args == (Access(arg, ()),)


def test_scalar_expr_hoisting_keeps_literal_and_scalar_args():
    program = """
        function f(n)
            A = Tensor(3, n[])
            return A
        end

        n: Scalar(0)
        A: Tensor(Dense(Dense(Element(0))))
        """
    hoisted, formats = _hoist(program)

    initialize, _ = hoisted.body.bodies
    assert initialize.args == (Literal(3), Access(Alias("n"), ()))
    # No aliases were added.
    assert formats == GlamParser().parse_glam(program)[1]


def test_scalar_expr_hoisting_keeps_sizes_and_the_scalars_they_bind():
    hoisted, _ = _hoist(
        """
        function f(G)
            nG1 = size(G, 1)
            A = Tensor(nG1[])
            return A
        end

        G: Tensor(Dense(Dense(Element(0.0))))
        A: Tensor(Dense(Element(0)))
        nG1: Scalar(0)
        """
    )

    # A size binds a scalar already, which the creation reads as is.
    bind, initialize, _ = hoisted.body.bodies
    assert bind == FunctionCall(Alias("nG1"), Literal(SIZE), (Alias("G"), Literal(1)))
    assert initialize.args == (Access(Alias("nG1"), ()),)


def test_scalar_expr_hoisting_records_the_formats_of_new_scalars():
    hoisted, formats = _hoist(
        """
        function f(n, x)
            values = Tensor(n[] + 1)
            if x[] < 0.5
                values[0] = 1
            end
            return values
        end

        n: Scalar(0)
        x: Scalar(0.0)
        values: Tensor(Dense(Element(0)))
        """
    )

    assign_arg, _, assign_condition, _, _ = hoisted.body.bodies
    assert formats[assign_arg.tns] == fiber_ftype((), np.int64(0))
    assert formats[assign_condition.tns] == fiber_ftype((), np.bool_(False))


def test_scalar_expr_hoisting_passes_custom_kernel_arguments_as_scalars():
    hoisted, formats = _hoist(
        """
        function f(G, n)
            nG0 = size(G, 0)
            I = diagonal(nG0[])
            J = diagonal(n[])
            return I
        end

        G: Tensor(Dense(SparseList(Element(Inf))))
        n: Scalar(0)
        I: Tensor(Dense(SparseList(Element(false))))
        J: Tensor(Dense(SparseList(Element(false))))
        nG0: Scalar(0)
        """
    )

    bind, diagonal, scalar_diagonal, _ = hoisted.body.bodies
    (arg,) = diagonal.args
    assert bind == FunctionCall(arg, Literal(SIZE), (Alias("G"), Literal(0)))
    assert formats[arg].ndim == 0
    assert diagonal == FunctionCall(Alias("I"), Literal("diagonal"), (arg,))
    # A scalar is passed as is.
    assert scalar_diagonal == FunctionCall(
        Alias("J"), Literal("diagonal"), (Alias("n"),)
    )
