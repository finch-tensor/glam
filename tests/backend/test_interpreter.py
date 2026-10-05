from collections.abc import Iterator
from unittest.mock import Mock

import finch
from finch.algebra import DynamicFill, is_dynamic
from finch.autoschedule import INTERPRET_NOTATION

import glam.interpreter as interpreter
from glam.interpreter import GlamInterpreter
from glam.ir.glam_op import full
from glam.ir.logic_nodes import (
    Alias,
    Break,
    Continue,
    Field,
    ForLoop,
    Function,
    IfElse,
    Literal,
    MapJoin,
    Plan,
    Produces,
    Query,
    Return,
    Table,
    While,
)


class FakeScheduler:
    """Stand-in for COMPILE_GLAM whose plans and kernels run ``run``."""

    def __init__(self, run=None):
        self.run = run

    def __call__(self, plan, bindings):
        return INTERPRET_NOTATION(plan)

    def run_with_kernel(self, plan, bindings):
        def kernel(*args):
            return self.run(plan, dict(zip(bindings, args, strict=True)))

        return self.run(plan, bindings), kernel, (), 0


def test_interpreter_evaluates_lowered_control_flow(monkeypatch):
    condition = Alias("condition")
    plan = Plan((Produces((condition,)),))
    results: Iterator[tuple[finch.Tensor, ...]] = iter(
        ((finch.Scalar(True),), (finch.Scalar(False),))
    )

    monkeypatch.setattr(
        interpreter, "COMPILE_GLAM", FakeScheduler(lambda _, __: next(results))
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

    result = GlamInterpreter()(function, finch.Scalar(2))

    assert result.item() is False


def test_interpreter_binds_dynamic_scalar_plan_output_before_scheduling(monkeypatch):
    t = Alias("t")
    plan = Plan((Produces((t,)),))
    function = Function(Literal("f"), (), (plan, Return((t,))))

    received = {}

    def run(_, bindings):
        received.update(bindings)
        return (bindings[t],)

    monkeypatch.setattr(interpreter, "COMPILE_GLAM", FakeScheduler(run))
    result = GlamInterpreter()(
        function, plan_output_fills={id(plan): {t: DynamicFill(0)}}
    )

    assert result.item() == 0
    assert is_dynamic(received[t].ftype.fill_value)
    assert is_dynamic(result.ftype.fill_value)


def test_interpreter_uses_glam_scheduler_for_eager_operations(monkeypatch):
    values = Alias("values")
    function = Function(
        Literal("f"),
        (),
        (
            Query(
                Table(values, (Field("i"),)),
                MapJoin(Literal(full), (Literal(3), Literal(2.0))),
            ),
            Return((values,)),
        ),
    )
    calls = []

    class Scheduler(FakeScheduler):
        def __call__(self, plan, bindings):
            calls.append(bindings)
            return super().__call__(plan, bindings)

    monkeypatch.setattr(interpreter, "COMPILE_GLAM", Scheduler())
    result = GlamInterpreter()(function)

    assert finch.to_numpy(result).tolist() == [2.0, 2.0, 2.0]
    assert calls == [{}]


def test_interpreter_reuses_cached_finch_jl_kernel_for_repeated_plan(monkeypatch):
    value = Alias("value")
    plan = Plan((Produces((value,)),))
    function = Function(Literal("f"), (value,), (plan, plan, Return((value,))))
    kernel = Mock(return_value=(finch.Scalar(3),))
    produces_calls = 0
    infer_shape_calls = 0
    original_produces = GlamInterpreter._produces
    original_infer_shape = Plan.infer_shape

    def produces(received_plan):
        nonlocal produces_calls
        produces_calls += 1
        return original_produces(received_plan)

    def infer_shape(self, bindings):
        nonlocal infer_shape_calls
        infer_shape_calls += 1
        return original_infer_shape(self, bindings)

    monkeypatch.setattr(GlamInterpreter, "_produces", staticmethod(produces))
    monkeypatch.setattr(Plan, "infer_shape", infer_shape)

    class Scheduler(FakeScheduler):
        def __init__(self):
            self.calls = 0

        def run_with_kernel(self, received_plan, bindings):
            self.calls += 1
            assert received_plan is plan
            assert tuple(bindings) == (value,)
            assert bindings[value].item() == 1
            return (finch.Scalar(2),), kernel, tuple(bindings.values()), len(bindings)

    scheduler = Scheduler()
    monkeypatch.setattr(interpreter, "COMPILE_GLAM", scheduler)
    result = GlamInterpreter()(function, finch.Scalar(1))

    assert result.item() == 3
    assert scheduler.calls == 1
    kernel.assert_called_once()
    assert kernel.call_args.args[0].item() == 2
    assert produces_calls == 1
    assert infer_shape_calls == 0


def test_interpreter_makes_arguments_dynamic_when_analysis_expects_it(monkeypatch):
    t = Alias("t")
    plan = Plan((Produces((t,)),))
    function = Function(Literal("f"), (t,), (plan, Return((t,))))
    received = {}

    def run(_, bindings):
        received.update(bindings)
        return (bindings[t],)

    monkeypatch.setattr(interpreter, "COMPILE_GLAM", FakeScheduler(run))
    argument = finch.ConstantScalar(0)
    assert not is_dynamic(argument.ftype.fill_value)
    result = GlamInterpreter()(
        function,
        argument,
        plan_argument_fills={id(plan): {t: DynamicFill(0)}},
    )

    assert is_dynamic(received[t].ftype.fill_value)
    assert result.item() == 0
