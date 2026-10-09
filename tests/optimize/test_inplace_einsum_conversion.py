from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser
from glam.ir import core_nodes as glm
from glam.passes.core_optimize.inplace_einsum_conversion import (
    convert_inplace_einsums,
)

i, j = glm.Index("i"), glm.Index("j")
D, G = glm.Alias("D"), glm.Alias("G")

# D[j] <<min>>= D[i] + G[i, j]
FOLD = glm.InplaceEinsum(
    glm.Literal(ffuncs.min),
    D,
    (j,),
    glm.Call(
        glm.Literal(ffuncs.add), (glm.Access(D, (i,)), glm.Access(G, (i, j)))
    ),
)


def _block(statements: str, *live_out: str):
    """The statements of a kernel block, which may read A, D, E, and G, and
    the aliases live at its end."""
    function = GlamParser().parse_glam(f"function f(A, D, E, G)\n{statements}\nend")
    return function.body.bodies, frozenset(glm.Alias(name) for name in live_out)


def test_converts_a_map_of_the_alias_and_a_reduction():
    block = _block(
        """
        T[j] min= D[i] + G[i, j]
        D[j] = min(D[j], T[j])
        """,
        "D",
    )
    assert convert_inplace_einsums(*block) == (FOLD,)


def test_converts_a_reduction_first_map_for_a_commutative_op():
    block = _block(
        """
        T[j] min= D[i] + G[i, j]
        D[j] = min(T[j], D[j])
        """,
        "D",
    )
    assert convert_inplace_einsums(*block) == (FOLD,)


def test_keeps_a_map_whose_op_differs_from_the_reduction():
    block = _block(
        """
        T[j] min= D[i] + G[i, j]
        D[j] = D[j] + T[j]
        """,
        "D",
    )
    assert convert_inplace_einsums(*block) == block[0]


def test_keeps_a_map_of_another_alias():
    block = _block(
        """
        T[j] min= D[i] + G[i, j]
        D[j] = min(E[j], T[j])
        """,
        "D",
    )
    assert convert_inplace_einsums(*block) == block[0]


def test_keeps_a_reduction_the_block_produces():
    block = _block(
        """
        T[j] min= D[i] + G[i, j]
        D[j] = min(D[j], T[j])
        """,
        "D",
        "T",
    )
    assert convert_inplace_einsums(*block) == block[0]


def test_keeps_a_definition_which_does_not_reduce():
    block = _block(
        """
        T[j] min= D[j]
        D[j] = min(D[j], T[j])
        """,
        "D",
    )
    assert convert_inplace_einsums(*block) == block[0]
