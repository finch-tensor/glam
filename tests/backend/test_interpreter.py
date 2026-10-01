from collections.abc import Iterator
from unittest.mock import Mock

import finch
from finch import ffuncs
from finch.algebra import DynamicFill, is_dynamic
from finch.autoschedule import INTERPRET_NOTATION
from finch.finch_logic import Alias as LogicAlias
from finch.finch_logic import Plan, Produces

from glam.interpreter import GlamInterpreter
from glam.backend.scheduler import GlamScheduler
from glam.ir.metadata import FILL
from glam.ir.op import full
from glam.ir.nodes import (
    Access,
    Alias,
    Body,
    Break,
    Continue,
    Call,
    Einsum,
    ForLoop,
    Function,
    IfElse,
    Index,
    Literal,
    OpaqueFinchLogicPlan,
    Return,
    While,
)


def test_interpreter_evaluates_lowered_control_flow():
    condition = Alias("condition")
    plan = OpaqueFinchLogicPlan(Plan((Produces((LogicAlias(condition.name),)),)))
    results: Iterator[tuple[finch.Tensor, ...]] = iter(
        ((finch.Scalar(True),), (finch.Scalar(False),))
    )

    def scheduler(_, __):
        return next(results)

    function = Function(
        Literal("f"),
        (Alias("n"),),
        Body(
            (
                plan,
                While(Access(condition, ()), (plan, Continue())),
                ForLoop(Index("i"), Access(Alias("n"), ()), (Break(),)),
                IfElse(
                    Access(condition, ()),
                    (Break(),),
                    (Return((condition,)),),
                ),
            )
        ),
    )

    result = GlamInterpreter(function, finch.Scalar(2), scheduler=scheduler)()

    assert result.item() is False


def test_interpreter_binds_dynamic_scalar_plan_output_before_scheduling():
    t = Alias("t")
    plan = OpaqueFinchLogicPlan(
        Plan((Produces((LogicAlias(t.name),)),)),
        metadata=((FILL, ((t.name, DynamicFill(0)),)),),
    )
    function = Function(Literal("f"), (), Body((plan, Return((t,)))))

    received = {}

    def scheduler(plan, bindings):
        if not bindings:
            return INTERPRET_NOTATION(plan)
        received.update(bindings)
        return (bindings[LogicAlias(t.name)],)

    result = GlamInterpreter(function, scheduler=scheduler)()

    assert result.item() == 0
    assert is_dynamic(received[LogicAlias(t.name)].ftype.fill_value)
    assert is_dynamic(result.ftype.fill_value)


def test_interpreter_uses_its_scheduler_for_eager_operations():
    values = Alias("values")
    function = Function(
        Literal("f"),
        (),
        Body(
            (
                Einsum(
                    Literal(ffuncs.overwrite),
                    values,
                    (Index("i"),),
                    Call(Literal(full), (Literal(3), Literal(2.0))),
                ),
                Return((values,)),
            )
        ),
    )
    calls = []

    def scheduler(plan, bindings=None):
        calls.append(bindings)
        assert bindings == {}
        return INTERPRET_NOTATION(plan)

    result = GlamInterpreter(function, scheduler=scheduler)()

    assert finch.to_numpy(result).tolist() == [2.0, 2.0, 2.0]
    assert calls == [{}]


def test_interpreter_reuses_cached_finch_jl_kernel_for_repeated_plan(monkeypatch):
    value = Alias("value")
    plan = OpaqueFinchLogicPlan(
        Plan((Produces((LogicAlias(value.name),)),))
    )
    function = Function(
        Literal("f"),
        (value,),
        Body((plan, plan, Return((value,)))),
    )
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

    class Scheduler(GlamScheduler):
        def __init__(self):
            self.calls = 0

        def run_with_kernel(self, received_plan, bindings):
            self.calls += 1
            assert received_plan is plan.plan
            assert tuple(bindings) == (LogicAlias(value.name),)
            assert bindings[LogicAlias(value.name)].item() == 1
            return (finch.Scalar(2),), kernel, tuple(bindings.values()), len(bindings)

    scheduler = Scheduler()
    result = GlamInterpreter(function, finch.Scalar(1), scheduler=scheduler)()

    assert result.item() == 3
    assert scheduler.calls == 1
    kernel.assert_called_once()
    assert kernel.call_args.args[0].item() == 2
    assert produces_calls == 1
    assert infer_shape_calls == 1
