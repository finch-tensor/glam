from collections.abc import Iterator

import finch
from finch.algebra import DynamicFill, is_dynamic
from finch.finch_logic import Alias as LogicAlias
from finch.finch_logic import Plan, Produces

from glam.interpreter import GlamInterpreter
from glam.ir.metadata import FILL
from glam.ir.nodes import (
    Access,
    Alias,
    Body,
    Break,
    Continue,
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

    def scheduler(_, bindings):
        received.update(bindings)
        return (bindings[LogicAlias(t.name)],)

    result = GlamInterpreter(function, scheduler=scheduler)()

    assert result.item() == 0
    assert is_dynamic(received[LogicAlias(t.name)].ftype.fill_value)
    assert is_dynamic(result.ftype.fill_value)
