import numpy as np
import pytest
from lark.exceptions import UnexpectedInput

from finch.algebra import ffuncs
from glam.frontend.lark.parser import GlamParser, SemanticError
from glam.ir.core_nodes import (
    Access,
    Alias,
    Break,
    Call,
    Continue,
    Einsum,
    Function,
    IfElse,
    IndexAssign,
    Initialize,
    Literal,
    Return,
    Size,
    TensorFormat,
    While,
)

VECTOR = "Tensor(Dense(Element(0.0)))"
MATRIX = "Tensor(Dense(Dense(Element(0.0))))"


def test_parser_builds_control_flow_nodes():
    program = GlamParser().parse_glam(
        f"""
        function relax(A: {VECTOR}, B: {VECTOR}, M: Scalar(0.0), N: Scalar(0.0))
            while M[] < N[]
                if B[i] < A[i]
                    B[i] = A[i]
                    continue
                else
                    break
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

    if_else = while_loop.bodies[0]
    assert isinstance(if_else, IfElse)
    einsum, continue_ = if_else.if_bodies
    assert isinstance(einsum, Einsum)
    assert einsum.op.val is ffuncs.overwrite
    assert isinstance(continue_, Continue)
    assert isinstance(if_else.else_bodies[0], Break)


def test_parser_builds_bellman_ford_ir():
    program = GlamParser().parse_glam(
        """
        function bellman_ford(G: Tensor(Dense(SparseList(Element(Inf)))), max_iter: Scalar(0))
            D = Tensor(Dense(Element(Inf)), size(G, 0))
            D[0] = 0.0
            t = Scalar(0)
            while t[] < max_iter[]
                D[j] min= D[i] + G[i, j]
                t[] = t[] + 1
            end
            return D
        end
        """
    )

    assert program.arg_formats == (
        TensorFormat(("Dense", "SparseList"), Literal(np.float64(np.inf))),
        TensorFormat((), Literal(np.int64(0))),
    )
    initialize_d, seed_d, initialize_t, while_loop, return_ = program.body.bodies
    assert initialize_d == Initialize(
        Alias("D"),
        TensorFormat(("Dense",), Literal(np.float64(np.inf))),
        (Size(Alias("G"), Literal(0)),),
    )
    assert seed_d == IndexAssign(Alias("D"), (Literal(0),), Literal(0.0))
    assert initialize_t == Initialize(
        Alias("t"), TensorFormat((), Literal(np.int64(0))), ()
    )
    assert isinstance(while_loop, While)
    assert isinstance(return_, Return)

    relax, increment_t = while_loop.bodies
    assert isinstance(relax, Einsum)
    assert relax.tns.name == "D"
    assert tuple(index.name for index in relax.idxs) == ("j",)
    assert relax.op.val is ffuncs.min
    assert isinstance(increment_t, Einsum)
    assert increment_t.tns.name == "t"


def test_parser_types_fills_by_their_literals():
    program = GlamParser().parse_glam(
        f"""
        function f(n: Scalar(0))
            a = Tensor(Dense(Element(false)), n[])
            b = Tensor(SparseList(Element(1)), n[])
            c = Tensor(Dense(Element(-Inf)), n[] + 1)
            return a
        end
        """
    )

    fills = [statement.format.fill.val for statement in program.body.bodies[:3]]
    assert [type(fill) for fill in fills] == [np.bool_, np.int64, np.float64]
    assert fills == [False, 1, -np.inf]
    (shape,) = program.body.bodies[2].args
    assert isinstance(shape, Call)


def test_parser_uses_finch_operators_for_equal_and_where_calls():
    program = GlamParser().parse_glam(
        f"""
        function select(A: {VECTOR}, B: {VECTOR})
            C = Tensor(Dense(Element(0.0)), size(A, 0))
            C[i] = where(equal(A[i], B[i]), A[i], B[i])
            return C
        end
        """
    )

    _, select, _ = program.body.bodies
    assert isinstance(select, Einsum)
    assert isinstance(select.arg, Call)
    assert select.arg.op.val is ffuncs.where
    equal, _, _ = select.arg.args
    assert isinstance(equal, Call)
    assert equal.op.val is ffuncs.equal


def test_parser_reads_true_and_false():
    program = GlamParser().parse_glam(
        f"""
        function f(A: {VECTOR})
            C = Tensor(Dense(Element(false)), size(A, 0))
            C[i] = where(A[i] > 0.0, true, false)
            return C
        end
        """
    )

    _, select, _ = program.body.bodies
    _, if_true, if_false = select.arg.args
    assert (if_true, if_false) == (Literal(True), Literal(False))


def test_parser_builds_in_place_updates_over_the_same_indices():
    program = GlamParser().parse_glam(
        f"""
        function f(D: {MATRIX}, E: {MATRIX}, G: {MATRIX})
            D[i, j] min= E[j, i]
            D[i, j] min= D[i, k] + G[k, j]
            return D
        end
        """
    )

    in_place, reduction, _ = program.body.bodies
    assert in_place.is_inplace
    assert in_place.op.val is ffuncs.min
    assert not reduction.is_inplace


@pytest.mark.parametrize(
    "statement",
    [
        "D[i, j] = E[i]",
        "D[i, j] min= E[i]",
        "D[i] = 0.0",
        "D[i] += E[j]",
        # Only op= may reduce.
        "D[i] = E[i, j]",
        "D[i] = D[i] + E[i, j]",
    ],
)
def test_parser_rejects_mismatched_indices(statement):
    with pytest.raises(SemanticError):
        GlamParser().parse_glam(
            f"""
            function f(D: {MATRIX}, E: {MATRIX})
                {statement}
                return D
            end
            """
        )


def test_parser_does_not_treat_assignments_as_in_place():
    program = GlamParser().parse_glam(
        f"""
        function f(D: {VECTOR}, E: {VECTOR})
            D[i] = min(D[i], E[i])
            return D
        end
        """
    )

    assert not program.body.bodies[0].is_inplace


def test_parser_allows_reinitializing_with_the_same_format():
    program = GlamParser().parse_glam(
        f"""
        function f(E: {VECTOR})
            D = Tensor(Dense(Element(0.0)), size(E, 0))
            D = Tensor(Dense(Element(0.0)), size(E, 0))
            return D
        end
        """
    )

    assert program.body.bodies[0] == program.body.bodies[1]


@pytest.mark.parametrize(
    "header, statements",
    [
        # Writes and reads need an initialized variable.
        (f"E: {VECTOR}", "D[i] = E[i]"),
        (f"E: {VECTOR}", "D[i] min= E[i]"),
        (f"E: {VECTOR}", "D[0] = 1.0"),
        (f"E: {VECTOR}", "D = Tensor(Dense(Element(0.0)), size(F, 0))"),
        # Arguments come with a format.
        (f"E: {VECTOR}", "E = Tensor(Dense(Element(0.0)), size(E, 0))"),
        # A variable has one format.
        (
            f"E: {VECTOR}",
            "D = Tensor(Dense(Element(0.0)), size(E, 0))\n"
            "D = Tensor(Dense(Element(1.0)), size(E, 0))",
        ),
        # Formats are Finch levels around an Element holding the fill.
        (f"E: {VECTOR}", "D = Tensor(Compressed(Element(0.0)), size(E, 0))"),
        (f"E: {VECTOR}", "D = Tensor(Dense(0.0), size(E, 0))"),
        (f"E: {VECTOR}", "D = Tensor(Element(Dense(Element(0.0))), size(E, 0))"),
        ("E: Tensor(Sparse(Pattern(false)))", "D = Scalar(0.0)"),
        # One extent per level.
        (f"E: {VECTOR}", "D = Tensor(Dense(Element(0.0)))"),
        (f"E: {VECTOR}", "D = Tensor(Dense(Element(0.0)), size(E, 0), size(E, 0))"),
        # One index per level.
        (f"E: {VECTOR}", "D = Tensor(Dense(Element(0.0)), size(E, 0))\nD[0, 1] = 1.0"),
        # Accesses use one index per dimension.
        (f"E: {VECTOR}", "D = Scalar(0.0)\nD[] = E[]"),
        (f"E: {VECTOR}", "D = Scalar(0.0)\nD[] += E[i, j]"),
        (f"E: {VECTOR}", "D = Scalar(0.0)\nD[i] = E[i]"),
        # E has no second axis.
        (f"E: {VECTOR}", "D = Tensor(Dense(Element(0.0)), size(E, 1))"),
        # size may only be a whole extent.
        (f"E: {VECTOR}", "D = Tensor(Dense(Element(0.0)), size(E, 0) + 1)"),
        (f"E: {VECTOR}", "D = Scalar(0)\nD[] = size(E, 0)"),
    ],
)
def test_parser_rejects_invalid_initializations(header, statements):
    with pytest.raises(SemanticError):
        GlamParser().parse_glam(
            f"""
            function f({header})
                {statements}
                return E
            end
            """
        )


def test_parser_requires_argument_formats():
    with pytest.raises(UnexpectedInput):
        GlamParser().parse_glam(
            """
            function f(E)
                return E
            end
            """
        )


def test_parser_reads_scalar_accesses_of_shape_arguments():
    program = GlamParser().parse_glam(
        """
        function f(n: Scalar(0))
            D = Tensor(Dense(Dense(Element(0.0))), n[], 3)
            return D
        end
        """
    )

    (initialize, _) = program.body.bodies
    assert initialize.args == (Access(Alias("n"), ()), Literal(3))
