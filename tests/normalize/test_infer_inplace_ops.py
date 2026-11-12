import pytest
from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser
from glam.ir import core_nodes as glm
from glam.passes.core_normalize.infer_inplace_ops import infer_inplace_op

i, j = glm.Index("i"), glm.Index("j")
A, B, C = glm.Alias("A"), glm.Alias("B"), glm.Alias("C")
VECTOR = "Tensor(Dense(Element(0.0)))"
MATRIX = "Tensor(Dense(Dense(Element(0.0))))"


def _statement(statement: str):
    """A statement which may read A, B, C, and the matrix G. A and B are
    matrices when statement writes A[i, j], and vectors otherwise."""
    tensor = MATRIX if statement.startswith("A[i, j]") else VECTOR
    function, _ = GlamParser().parse_glam(
        f"function f(A, B, C, G)\n{statement}\nend\n"
        f"A: {tensor}\nB: {tensor}\nC: {VECTOR}\nG: {MATRIX}"
    )
    return function.body.bodies[0]


@pytest.mark.parametrize(
    "statement",
    ["A[i] = min(A[i], B[i])", "A[i] = min(B[i], A[i])"],
)
def test_infers_an_update_of_the_alias(statement):
    assert infer_inplace_op(_statement(statement)) == glm.Einsum(
        glm.Literal(ffuncs.min), A, (i,), glm.Access(B, (i,))
    )


def test_infers_an_update_from_an_operator():
    assert infer_inplace_op(_statement("A[i, j] = B[j, i] + A[i, j]")) == (
        glm.Einsum(glm.Literal(ffuncs.add), A, (i, j), glm.Access(B, (j, i)))
    )


def test_combines_the_other_arguments_of_an_associative_op():
    statement = _statement("A[i] = min(B[i], A[i], C[i])")
    assert infer_inplace_op(statement) == glm.Einsum(
        glm.Literal(ffuncs.min),
        A,
        (i,),
        glm.PointwiseCall(glm.Literal(ffuncs.min), (glm.Access(B, (i,)), glm.Access(C, (i,)))),
    )


@pytest.mark.parametrize(
    "statement",
    [
        # Not an op= operator.
        "A[i] = A[i] - B[i]",
        "A[i] = B[i] - A[i]",
        # Reads a transpose of the alias.
        "A[i, j] = A[j, i] + B[i, j]",
        # The update would broadcast over i.
        "A[i] = A[i] + 1",
        # Already a reduction.
        "A[i] min= A[i] + G[i, j]",
        # Does not read the alias.
        "A[i] = min(B[i], C[i])",
    ],
)
def test_keeps_statements_which_do_not_update_the_alias(statement):
    statement = _statement(statement)
    assert infer_inplace_op(statement) == statement
