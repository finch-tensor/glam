from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser
from glam.ir import core_nodes as glm
from glam.passes.core_optimize.inline_single_read_intermediates import (
    inline_single_read_intermediates,
)


def _block(statements: str, *live_out: str):
    """The statements of a kernel block, which may read A, D, E, and G, and
    the aliases live at its end."""
    vector = "Tensor(Dense(Element(0.0)))"
    function, _ = GlamParser().parse_glam(
        "function f(A, D, E, G)\n"
        "nD0 = size(D, 0)\n"
        "F = Tensor(nD0[])\n"
        "X = Tensor(nD0[])\n"
        "Y = Tensor(nD0[])\n"
        f"{statements}\nend\n"
        f"A: {vector}\nD: {vector}\nE: {vector}\n"
        "G: Tensor(Dense(Dense(Element(0.0))))\n"
        f"F: {vector}\nX: {vector}\nY: {vector}"
    )
    bodies = tuple(
        body for body in function.body.bodies if not isinstance(body, glm.FunctionCall)
    )
    return bodies, frozenset(glm.Alias(name) for name in live_out)


def test_inlines_an_intermediate_read_once():
    block = _block(
        """
        X[j] = D[j] + 1.0
        E[j] = min(X[j], D[j])
        """,
        "E",
    )
    assert inline_single_read_intermediates(*block) == _block(
        "E[j] = min(D[j] + 1.0, D[j])", "E"
    )[0]


def test_keeps_an_intermediate_the_block_produces():
    block = _block(
        """
        X[j] = D[j] + 1.0
        E[j] = min(X[j], D[j])
        """,
        "E",
        "X",
    )
    assert inline_single_read_intermediates(*block) == block[0]


def test_keeps_an_intermediate_read_twice():
    block = _block(
        """
        X[j] = D[j] + 1.0
        E[j] = min(X[j], D[j])
        F[j] = min(X[j], D[j])
        """,
        "E",
        "F",
    )
    assert inline_single_read_intermediates(*block) == block[0]


def test_keeps_an_intermediate_whose_operands_are_overwritten_before_the_read():
    block = _block(
        """
        X[j] = D[j] + 1.0
        D[j] = A[j]
        E[j] = min(X[j], D[j])
        """,
        "D",
        "E",
    )
    assert inline_single_read_intermediates(*block) == block[0]


def test_keeps_an_intermediate_broadcast_over_its_indices():
    # B[i, j] = A[i] is broadcast over j, so the sum over j of B is not the
    # sum over j of A. The parser rejects broadcasts, so it is built directly.
    i, j = glm.Index("i"), glm.Index("j")
    A, B, C = glm.Alias("A"), glm.Alias("B"), glm.Alias("C")
    statements = (
        glm.Einsum(glm.Literal(ffuncs.overwrite), B, (i, j), glm.Access(A, (i,))),
        glm.Einsum(glm.Literal(ffuncs.add), C, (i,), glm.Access(B, (i, j))),
    )
    assert inline_single_read_intermediates(statements, frozenset({C})) == statements


def test_keeps_an_intermediate_which_reduces():
    block = _block(
        """
        X[j] min= D[i] + G[i, j]
        E[j] = min(X[j], D[j])
        """,
        "E",
    )
    assert inline_single_read_intermediates(*block) == block[0]


def test_keeps_an_intermediate_read_with_other_indices():
    block = _block(
        """
        X[i] = D[i] + 1.0
        E[j] = min(X[j], D[j])
        """,
        "E",
    )
    assert inline_single_read_intermediates(*block) == block[0]


def test_inlines_a_chain_of_intermediates():
    block = _block(
        """
        X[j] = D[j]
        Y[j] = X[j] + 1.0
        E[j] = min(Y[j], D[j])
        """,
        "E",
    )
    assert inline_single_read_intermediates(*block) == _block(
        "E[j] = min(D[j] + 1.0, D[j])", "E"
    )[0]
