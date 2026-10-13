import numpy as np
from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser
from glam.ir import core_nodes as glm
from glam.passes.core_normalize.reduction_accumulators import (
    add_reduction_accumulators,
)
from glam.passes.utils import static_formats
from finch.compile import dimension

i, j = glm.Index("i"), glm.Index("j")
s, D = glm.Alias("s"), glm.Alias("D")


def _block(statements: str, formats: str):
    """The statements of a kernel block, which may read the vector A and the
    matrix G, and the formats of its aliases."""
    function = GlamParser().parse_glam(
        f"function f(A, G)\n{statements}\nend\n"
        "A = Tensor(Dense(Element(0)))\n"
        f"G = Tensor(Dense(Dense(Element(0.0))))\n{formats}"
    )
    *initializations, body = function.body.bodies
    return (body,), static_formats(function)


def test_reduction_from_another_fill_reduces_into_an_accumulator():
    block, formats = _block(
        "D = Tensor(size(G, 1))\nD[j] += G[i, j]", "D = Tensor(Dense(Element(1.0)))"
    )
    initialize, reduce, copy = add_reduction_accumulators(block, formats)

    acc = reduce.tns
    assert initialize == glm.Initialize(acc, (glm.Call(glm.Literal(dimension), (D, glm.Literal(0))),))
    assert formats[acc] == glm.TensorFormat(("Dense",), glm.Literal(np.float64(0.0)))
    assert reduce == glm.Einsum(glm.Literal(ffuncs.add), acc, (j,), block[0].arg)
    assert copy == glm.Einsum(
        glm.Literal(ffuncs.overwrite), D, (j,), glm.Access(acc, (j,))
    )


def test_accumulators_have_the_shape_of_the_alias():
    block, formats = _block(
        "D = Tensor(size(G, 1))\nD[j] min= G[i, j]", "D = Tensor(Dense(Element(0.0)))"
    )
    initialize, reduce, _ = add_reduction_accumulators(block, formats)

    assert formats[reduce.tns] == glm.TensorFormat(
        ("Dense",), glm.Literal(np.float64(np.inf))
    )
    assert initialize.args == (glm.Call(glm.Literal(dimension), (D, glm.Literal(0))),)


def test_reduction_from_the_fill_is_unchanged():
    block, formats = _block(
        "D = Tensor(size(G, 1))\nD[j] min= G[i, j]", "D = Tensor(Dense(Element(Inf)))"
    )
    before = dict(formats)
    assert add_reduction_accumulators(block, formats) == list(block)
    assert formats == before


def test_updates_are_unchanged():
    block, formats = _block(
        "D = Tensor(size(G, 1))\nD[j] += G[j, j]", "D = Tensor(Dense(Element(1.0)))"
    )
    assert add_reduction_accumulators(block, formats) == list(block)


def test_scalar_reductions_are_unchanged():
    # A scalar's fill is the init of the reductions into it.
    block, formats = _block("s[] += A[i]", "")
    before = dict(formats)
    assert add_reduction_accumulators(block, formats) == list(block)
    assert formats == before
