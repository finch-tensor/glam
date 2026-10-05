from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from unittest.mock import Mock

import finch
import numpy as np
import pytest
from finch.algebra import DynamicFill, StaticFill, is_dynamic
from finch.tensor import BufferizedNDArray

from glam.interpreter import GlamInterpreter
from glam.ir.glam_op import full
from glam.ir.logic_nodes import (
    Alias,
    Break,
    Continue,
    EagerQuery,
    Field,
    ForLoop,
    Function,
    IfElse,
    Literal,
    Plan,
    Produces,
    Query,
    Return,
    Table,
    While,
)


@dataclass
class FakeCompiledPlan:
    """Stand-in for a CompiledPlan whose kernel is ``kernel``."""

    kernel: Callable
    arguments: dict = field(default_factory=dict)
    produced: tuple = ()
    defined: dict = field(default_factory=dict)

    def destinations(self, arguments):
        return tuple(finch.Scalar(0) for _ in self.defined)


def test_interpreter_evaluates_lowered_control_flow():
    condition = Alias("condition")
    plan = Plan(
        (Query(Table(condition, ()), Literal(True)), Produces((condition,)))
    )
    results: Iterator[tuple[finch.Tensor, ...]] = iter(
        ((finch.Scalar(True),), (finch.Scalar(False),))
    )
    compiled = FakeCompiledPlan(
        lambda *_: next(results),
        produced=(condition,),
        defined={condition: finch.Scalar(True).ftype},
    )

    function = Function(
        Literal("f"),
        (Alias("n"),),
        (
            plan,
            While(Table(condition, ()), (plan, Continue())),
            ForLoop(Field("i"), Table(Alias("n"), ()), (Break(),)),
            IfElse(
                Table(condition, ()),
                (Break(),),
                (Return((condition,)),),
            ),
        ),
    )

    result = GlamInterpreter()(
        function, finch.Scalar(2), plan_kernels={id(plan): compiled}
    )

    assert result.item() is False


def test_interpreter_evaluates_eager_operations_to_python_tensors():
    values = Alias("values")
    function = Function(
        Literal("f"),
        (),
        (
            EagerQuery(
                Table(values, (Field("i"),)), Literal(full), (Literal(3), Literal(2.0))
            ),
            Return((values,)),
        ),
    )

    result = GlamInterpreter()(function, plan_kernels={})

    # Python owns the storage, so plans can give the result the fill they
    # were compiled for.
    assert isinstance(result, BufferizedNDArray)
    assert finch.to_numpy(result).tolist() == [2.0, 2.0, 2.0]
    assert is_dynamic(result.ftype.fill_value)
    assert result.ftype.fill_value.value == 2.0


def test_interpreter_passes_destinations_only_on_a_plans_first_evaluation():
    value, temporary = Alias("value"), Alias("temporary")
    plan = Plan((Produces((value,)),))
    function = Function(Literal("f"), (value,), (plan, plan, Return((value,))))
    kernel = Mock(side_effect=[(finch.Scalar(2),), (finch.Scalar(3),)])
    compiled = FakeCompiledPlan(
        kernel,
        arguments={value: finch.Scalar(1).ftype},
        produced=(value,),
        defined={temporary: finch.Scalar(0).ftype},
    )
    interpreter = GlamInterpreter()

    for _ in range(2):
        kernel.reset_mock(side_effect=True)
        kernel.side_effect = [(finch.Scalar(2),), (finch.Scalar(3),)]
        result = interpreter(function, finch.Scalar(1), plan_kernels={id(plan): compiled})

        assert result.item() == 3
        first, second = kernel.call_args_list
        assert first.args[0].item() == 1
        assert first.args[1] is not None
        assert second.args[0].item() == 2
        assert second.args[1] is None


def test_interpreter_gives_arguments_the_fills_kernels_were_compiled_for():
    t, u = Alias("t"), Alias("u")
    plan = Plan((Produces((t, u)),))
    function = Function(Literal("f"), (t, u), (plan, Return((t, u))))
    static = finch.ConstantScalar(0)
    dynamic = finch.asarray(np.array([1.0])).with_fill(DynamicFill(5.0))
    assert not is_dynamic(static.ftype.fill_value)
    compiled = FakeCompiledPlan(
        lambda *args: args,
        arguments={
            t: static.ftype.with_fill(DynamicFill(0)),
            u: dynamic.ftype.with_fill(StaticFill(5.0)),
        },
        produced=(t, u),
    )

    t_result, u_result = GlamInterpreter()(
        function, static, dynamic, plan_kernels={id(plan): compiled}
    )

    assert is_dynamic(t_result.ftype.fill_value)
    assert t_result.item() == 0
    assert u_result.ftype.fill_value == StaticFill(5.0)
    assert finch.to_numpy(u_result).tolist() == [1.0]


def test_interpreter_rejects_plans_without_kernels():
    plan = Plan((Produces(()),))
    function = Function(Literal("f"), (), (plan, Return(())))

    with pytest.raises(ValueError, match="not compiled"):
        GlamInterpreter()(function, plan_kernels={})


def test_interpreter_requires_plan_kernels():
    function = Function(Literal("f"), (), (Return(()),))

    with pytest.raises(ValueError, match="requires plan_kernels"):
        GlamInterpreter.validate_inputs(function, plan_kernels=None)
