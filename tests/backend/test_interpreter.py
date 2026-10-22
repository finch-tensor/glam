from collections.abc import Iterator
from unittest.mock import Mock

import finch
import numpy as np
import pytest
from finch.algebra import StaticFill
from finch.compile_jl.runtime import JuliaOwnedTensor

from glam.backend.interpreter import GlamInterpreter
from glam.ir.assembly_nodes import (
    Break,
    Continue,
    Function,
    IfElse,
    Initialize,
    OpaqueFinchKernel,
    Return,
    While,
)
from glam.ir.core_nodes import Alias, Literal
from glam.ir.formats import fiber_ftype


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
    ftype = fiber_ftype(("Dense",), np.float64(2.0))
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
    ftype = fiber_ftype((), np.int64(5))
    function = Function(
        Literal("f"), (), (Initialize(count, ftype, ()), Return((count,)))
    )

    assert GlamInterpreter()(function).item() == 5


def test_interpreter_initializes_with_literal_and_scalar_extents():
    n, B = Alias("n"), Alias("B")
    ftype = fiber_ftype(("Dense", "Dense"), np.float64(0.0))
    function = Function(
        Literal("f"),
        (n,),
        (Initialize(B, ftype, (Literal(4), n)), Return((B,))),
    )

    result = GlamInterpreter()(function, finch.Scalar(2))

    assert tuple(result.shape) == (4, 2)
    assert finch.to_numpy(result).tolist() == [[0.0, 0.0]] * 4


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
