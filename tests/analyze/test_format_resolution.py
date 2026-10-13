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
from glam.passes.passes import GlamPassContext

PROGRAM = """
function f(A: Tensor(Dense(Element(0.0))), n: Scalar(0))
    D = Tensor(SparseList(Element(false)), n[])
    t = Scalar(1)
    while t[] < n[]
        E = Tensor(Dense(Element(Inf)), size(A, 0))
        t[] = t[] + 1
    end
    return D
end
"""


def test_format_resolution_records_declared_formats():
    function = GlamParser().parse_glam(PROGRAM)
    context = GlamPassContext(function)
    assert FormatResolutionPass().run(function, context) is function

    assert context.get_result(FormatResolutionPass) == {
        Alias("A"): TensorFormat(("Dense",), Literal(np.float64(0.0))),
        Alias("n"): TensorFormat((), Literal(np.int64(0))),
        Alias("D"): TensorFormat(("SparseList",), Literal(np.False_)),
        Alias("t"): TensorFormat((), Literal(np.int64(1))),
        Alias("E"): TensorFormat(("Dense",), Literal(np.float64(np.inf))),
    }


def test_runtime_ftypes_take_arguments_from_the_runtime():
    function = GlamParser().parse_glam(PROGRAM)
    context = GlamPassContext(function)
    FormatResolutionPass().run(function, context)
    A, n = finch.asarray(np.zeros(3)), finch.Scalar(3)
    context.set_runtime_args((A, n))

    ftypes = runtime_ftypes(function, context)

    assert ftypes[Alias("A")] == A.ftype
    assert ftypes[Alias("n")] == n.ftype
    assert isinstance(ftypes[Alias("D")], FiberTensorFType)
    assert ftypes[Alias("D")].fill_value.value == np.False_
    assert ftypes[Alias("E")].fill_value.value == np.inf


def test_runtime_ftypes_need_runtime_arguments():
    function = GlamParser().parse_glam(PROGRAM)
    context = GlamPassContext(function)
    FormatResolutionPass().run(function, context)

    with pytest.raises(ValueError, match="runtime arguments"):
        runtime_ftypes(function, context)
