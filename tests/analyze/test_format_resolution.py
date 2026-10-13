import finch
import numpy as np
import pytest
from finch.tensor import FiberTensorFType

from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import Alias, Literal, TensorFormat
from glam.passes.core_analyze.format_resolution import (
    FormatResolutionPass,
    runtime_ftypes,
)
from glam.passes.core_analyze.scalar_formats import ScalarFormatAnalysis
from glam.passes.passes import GlamPassContext

PROGRAM = """
function f(A, n)
    D = Tensor(n[])
    t[] = 1
    while t[] < n[]
        E = Tensor(size(A, 0))
        t[] = t[] + 1
    end
    return D
end

A = Tensor(Dense(Element(0.0)))
D = Tensor(SparseList(Element(false)))
E = Tensor(Dense(Element(Inf)))
"""


def _analyze(program: str, args: tuple):
    """The function of program and a context with its formats found."""
    function = GlamParser().parse_glam(program)
    context = GlamPassContext(function, args)
    FormatResolutionPass().run(function, context)
    ScalarFormatAnalysis().run(function, context)
    return function, context


def test_format_resolution_records_declared_formats():
    function = GlamParser().parse_glam(PROGRAM)
    context = GlamPassContext(function)
    assert FormatResolutionPass().run(function, context) is function

    # Scalars take no declared format.
    assert context.get_result(FormatResolutionPass) == {
        Alias("A"): TensorFormat(("Dense",), Literal(np.float64(0.0))),
        Alias("D"): TensorFormat(("SparseList",), Literal(np.False_)),
        Alias("E"): TensorFormat(("Dense",), Literal(np.float64(np.inf))),
    }


def test_runtime_ftypes_take_arguments_from_the_runtime():
    A, n = finch.asarray(np.zeros(3)), finch.Scalar(3)
    function, context = _analyze(PROGRAM, (A, n))

    ftypes = runtime_ftypes(function, context)

    assert ftypes[Alias("A")] == A.ftype
    assert ftypes[Alias("n")] == n.ftype
    assert isinstance(ftypes[Alias("D")], FiberTensorFType)
    assert ftypes[Alias("D")].fill_value.value == np.False_
    assert ftypes[Alias("E")].fill_value.value == np.inf
    assert ftypes[Alias("t")].ndim == 0


def test_runtime_ftypes_need_runtime_arguments():
    function = GlamParser().parse_glam(PROGRAM)
    context = GlamPassContext(function)
    FormatResolutionPass().run(function, context)

    with pytest.raises(ValueError, match="runtime arguments"):
        runtime_ftypes(function, context)


def test_scalar_formats_come_from_their_definitions():
    _, context = _analyze(
        """
        function f(A, x)
            t[] = 0
            y[] = x[] * 2.0
            m[] min= A[i]
            any[] = false
            any[] or= A[i] > 1.0
            return m
        end

        A = Tensor(Dense(Element(0.0)))
        """,
        (finch.asarray(np.zeros(3)), finch.Scalar(1.5)),
    )

    formats = context.get_result(ScalarFormatAnalysis)
    t, y, m, any_ = (formats[Alias(name)] for name in ("t", "y", "m", "any"))
    # t is an integer from its literal, and y a float from the argument x.
    assert t == TensorFormat((), Literal(np.int64(0)))
    assert np.asarray(y.fill.val).dtype == np.float64
    # A reduction starts from the fill of the scalar it writes.
    assert m.fill.val == np.inf
    assert any_ == TensorFormat((), Literal(np.False_))
