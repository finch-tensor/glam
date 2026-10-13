from collections.abc import Iterator
from unittest.mock import Mock

import finch
import numpy as np
import pytest
from finch.algebra import StaticFill
from finch.compile_jl.runtime import JuliaOwnedTensor

from glam.interpreter import GlamInterpreter
from glam.ir.assembly_nodes import (
    Break,
    Continue,
    Function,
    IfElse,
    IndexAssign,
    Initialize,
    OpaqueFinchKernel,
    Return,
    While,
)
from glam.ir.core_nodes import Alias, Literal, Size, TensorFormat
from glam.ir.formats import format_ftype


@pytest.fixture(autouse=True)
def fake_unallocated_tensors(monkeypatch):
    """Give unbound kernel arguments Python scalars, as fake kernels have no runtime."""

    def materialize(compiled, bound):
        return {
            alias: finch.Scalar(0)
            for alias in compiled.arguments
            if alias not in bound
        }

    monkeypatch.setattr(
        GlamInterpreter, "_materialize_unallocated_tensors", staticmethod(materialize)
    )


def test_interpreter_evaluates_control_flow():
    condition = Alias("condition")
    results: Iterator[tuple[finch.Tensor, ...]] = iter(
        ((finch.Scalar(True),), (finch.Scalar(False),))
    )

    def kernel():
        # A kernel which computes condition, taking it as an argument.
        return OpaqueFinchKernel(
            lambda *_: next(results),
            {condition: finch.Scalar(True).ftype},
            (),
            (condition,),
            {},
        )

    function = Function(
        Literal("f"),
        (Alias("n"),),
        (
            kernel(),
            While(condition, (kernel(), Continue())),
            IfElse(condition, (Break(),), (Return((condition,)),)),
        ),
    )

    result = GlamInterpreter()(function, finch.Scalar(2))

    assert result.item() is False


def test_interpreter_initializes_tensors_filled_with_their_fill():
    values = Alias("values")
    ftype = format_ftype(TensorFormat(("Dense",), Literal(np.float64(2.0))))
    function = Function(
        Literal("f"),
        (),
        (Initialize(values, ftype, (Literal(3),)), Return((values,))),
    )

    result = GlamInterpreter()(function)

    assert isinstance(result, JuliaOwnedTensor)
    assert finch.to_numpy(result).tolist() == [2.0, 2.0, 2.0]
    assert result.ftype.fill_value == StaticFill(2.0)


def test_interpreter_initializes_scalars_to_their_fill():
    count = Alias("count")
    ftype = format_ftype(TensorFormat((), Literal(np.int64(5))))
    function = Function(
        Literal("f"), (), (Initialize(count, ftype, ()), Return((count,)))
    )

    assert GlamInterpreter()(function).item() == 5


def test_interpreter_initializes_with_the_sizes_of_other_tensors():
    A, n, B = Alias("A"), Alias("n"), Alias("B")
    ftype = format_ftype(TensorFormat(("Dense", "Dense"), Literal(np.float64(0.0))))
    function = Function(
        Literal("f"),
        (A, n),
        (Initialize(B, ftype, (Size(A, Literal(0)), n)), Return((B,))),
    )

    result = GlamInterpreter()(function, finch.asarray(np.ones(4)), finch.Scalar(2))

    assert tuple(result.shape) == (4, 2)
    assert finch.to_numpy(result).tolist() == [[0.0, 0.0]] * 4


def test_interpreter_assigns_zero_based_indices():
    D = Alias("D")
    ftype = format_ftype(TensorFormat(("Dense",), Literal(np.float64(np.inf))))
    function = Function(
        Literal("f"),
        (),
        (
            Initialize(D, ftype, (Literal(3),)),
            IndexAssign(D, (Literal(1),), Literal(np.float64(0.0))),
            Return((D,)),
        ),
    )

    result = GlamInterpreter()(function)

    assert finch.to_numpy(result).tolist() == [np.inf, 0.0, np.inf]


def test_interpreter_assigns_into_a_copy_of_an_argument():
    A = Alias("A")
    argument = finch.asarray(np.zeros(3))
    function = Function(
        Literal("f"),
        (A,),
        (IndexAssign(A, (Literal(2),), Literal(np.float64(1.0))), Return((A,))),
    )

    result = GlamInterpreter()(function, argument)

    assert finch.to_numpy(result).tolist() == [0.0, 0.0, 1.0]
    assert finch.to_numpy(argument).tolist() == [0.0, 0.0, 0.0]


def test_interpreter_leases_unbound_arguments_on_every_evaluation():
    value, temporary = Alias("value"), Alias("temporary")
    kernel = Mock(side_effect=[(finch.Scalar(2),), (finch.Scalar(3),)])
    compiled = OpaqueFinchKernel(
        kernel,
        {value: finch.Scalar(1).ftype, temporary: finch.Scalar(0).ftype},
        (value,),
        (value,),
        {},
    )
    function = Function(Literal("f"), (value,), (compiled, compiled, Return((value,))))

    result = GlamInterpreter()(function, finch.Scalar(1))

    assert result.item() == 3
    first, second = kernel.call_args_list
    assert first.args[0].item() == 1
    assert first.args[1] is not None
    assert second.args[0].item() == 2
    assert second.args[1] is not None


def test_interpreter_requires_finch_tensor_arguments():
    function = Function(Literal("f"), (Alias("A"),), (Return(()),))

    with pytest.raises(TypeError, match="must be Finch tensors"):
        GlamInterpreter.validate_inputs(function, 1)
