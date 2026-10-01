import finch
from finch.algebra import StaticFill, is_dynamic
from finch.finch_logic import Plan, Produces

import glam.runtime as runtime
from glam.ir.nodes import Access, Einsum, OpaqueFinchLogicPlan, Return, While
from glam.runtime import GlamExecutor
from glam.ir.metadata import FILL, get_metadata


def test_executor_lowers_bellman_ford_to_finch_logic_plans(monkeypatch):
    executor = GlamExecutor(
        """
        function bellman_ford_standard(G, n, max_iter, source)
            D[i] = full(n[], Inf)
            D[i] = where(equal(arange(n[]), source[]), 0.0, D[i])
            t[] = 0
            while t[] < max_iter[]
                D[j] min= D[i] + G[i, j]
                t[] = t[] + 1
            end
            return D
        end
        """
    )

    expected = object()
    received = {}

    class Interpreter:
        def __init__(self, program, *args):
            received["program"] = program
            received["args"] = args

        def __call__(self):
            return expected

    monkeypatch.setattr(runtime, "GlamInterpreter", Interpreter)
    arguments = tuple(finch.Scalar(value) for value in range(4))

    assert executor(*arguments) is expected
    assert received["args"] == arguments

    full_initialization, source_shape_initialization, initialization, loop, return_ = (
        executor.program.body.bodies
    )
    assert isinstance(full_initialization, Einsum)
    assert isinstance(source_shape_initialization, Einsum)
    assert isinstance(initialization, OpaqueFinchLogicPlan)
    assert isinstance(initialization.plan, Plan)
    assert isinstance(initialization.plan.bodies[-1], Produces)
    assert isinstance(loop, While)
    assert isinstance(loop.cond, Access)
    assert isinstance(loop.bodies[0], OpaqueFinchLogicPlan)
    assert isinstance(loop.bodies[0].plan, Plan)
    assert isinstance(loop.bodies[0].plan.bodies[-1], Produces)
    assert isinstance(return_, Return)


def test_executor_evaluates_eager_only_operations():
    arange_executor = GlamExecutor(
        """
        function arange_program(n)
            values[i] = arange(n[])
            return values
        end
        """
    )
    full_executor = GlamExecutor(
        """
        function full_program(n)
            values[i] = full(n[], 2.0)
            return values
        end
        """
    )

    n = finch.Scalar(3)
    assert finch.to_numpy(arange_executor(n)).tolist() == [0, 1, 2]
    full_result = full_executor(n)
    assert finch.to_numpy(full_result).tolist() == [2.0, 2.0, 2.0]
    assert is_dynamic(full_result.ftype.fill_value)
    assert full_result.ftype.fill_value.value == 2.0
    eager = full_executor.program.body.bodies[0]
    assert get_metadata(eager, FILL) == StaticFill(2.0)
