import numpy as np
from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser
from glam.ir import core_nodes as glm
from glam.passes.core_normalize.reduction_accumulators import (
    add_reduction_accumulators,
)
from glam.passes.utils import static_formats

i, j = glm.Index("i"), glm.Index("j")
s, D = glm.Alias("s"), glm.Alias("D")


def _block(statements: str):
    """The statements of a kernel block, which may read the vector A and the
    matrix G, and the formats of its aliases."""
    function = GlamParser().parse_glam(
        "function f(A: Tensor(Dense(Element(0))), G: Tensor(Dense(Dense(Element(0.0)))))"
        f"\n{statements}\nend"
    )
    *initializations, body = function.body.bodies
    return (body,), static_formats(function)


def test_reduction_from_another_fill_reduces_into_an_accumulator():
    block, formats = _block("s = Scalar(1)\ns[] += A[i]")
    initialize, reduce, copy = add_reduction_accumulators(block, formats)

    acc = reduce.tns
    assert initialize == glm.Initialize(
        acc, glm.TensorFormat((), glm.Literal(np.int64(0))), ()
    )
    assert reduce == glm.Einsum(glm.Literal(ffuncs.add), acc, (), block[0].arg)
    assert copy == glm.Einsum(
        glm.Literal(ffuncs.overwrite), s, (), glm.Access(acc, ())
    )


def test_accumulators_have_the_shape_of_the_alias():
    block, formats = _block("D = Tensor(Dense(Element(0.0)), size(G, 1))\nD[j] min= G[i, j]")
    initialize, _, _ = add_reduction_accumulators(block, formats)

    assert initialize.format == glm.TensorFormat(
        ("Dense",), glm.Literal(np.float64(np.inf))
    )
    assert initialize.args == (glm.Size(D, glm.Literal(0)),)


def test_reduction_from_the_fill_is_unchanged():
    block, formats = _block("D = Tensor(Dense(Element(Inf)), size(G, 1))\nD[j] min= G[i, j]")
    assert add_reduction_accumulators(block, formats) == list(block)


def test_updates_are_unchanged():
    block, formats = _block("s = Scalar(1)\ns[] += 1")
    assert add_reduction_accumulators(block, formats) == list(block)
