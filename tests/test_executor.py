import finch
import numpy as np
from finch.algebra import is_dynamic
from finch.finch_logic import Plan, Produces

import glam.executor as executor_module
from glam.ir.logic_nodes import EagerQuery, MapJoin, Return, Table, While
from glam.executor import GlamExecutor


def test_executor_lowers_bellman_ford_to_finch_logic_plans(monkeypatch):
    expected = object()
    received = {}

    class Interpreter:
        def __call__(self, program, *args, plan_kernels):
            received["program"] = program
            received["args"] = args
            received["plan_kernels"] = plan_kernels
            return expected

    monkeypatch.setattr(executor_module, "GlamInterpreter", Interpreter)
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

    # Plans are scheduled and compiled before they are interpreted, so G must
    # be a matrix.
    arguments = (
        finch.asarray(np.zeros((3, 3))),
        *(finch.Scalar(value) for value in range(1, 4)),
    )

    assert executor(*arguments) is expected
    assert received["args"] == arguments

    full_initialization, source_shape_initialization, initialization, loop, return_ = (
        executor.program.bodies
    )
    assert isinstance(full_initialization, EagerQuery)
    assert isinstance(full_initialization.rhs, MapJoin)
    assert isinstance(source_shape_initialization, EagerQuery)
    assert isinstance(initialization, Plan)
    assert isinstance(initialization.bodies[-1], Produces)
    assert isinstance(loop, While)
    assert isinstance(loop.cond, Table)
    assert isinstance(loop.bodies[0], Plan)
    assert isinstance(loop.bodies[0].bodies[-1], Produces)
    # Each scheduled plan is compiled to a kernel before it is interpreted.
    assert set(received["plan_kernels"]) == {id(initialization), id(loop.bodies[0])}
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


def test_executor_reuses_lowered_plans_across_calls():
    executor = GlamExecutor(
        """
        function f(A, B)
            C[] = A[] + B[]
            return C
        end
        """
    )

    assert executor(finch.Scalar(1), finch.Scalar(2)).item() == 3
    first_plan = executor.program.bodies[0]
    assert executor(finch.Scalar(3), finch.Scalar(4)).item() == 7
    assert executor.program.bodies[0] is first_plan


def test_executor_runs_bellman_ford_with_compiled_plans():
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
    inf = np.inf
    G = finch.asarray(np.array([[0.0, 1.0, 4.0], [inf, 0.0, 2.0], [inf, inf, 0.0]]))

    for source, expected in ((0, [0.0, 1.0, 3.0]), (1, [inf, 0.0, 2.0])):
        result = executor(
            G, finch.Scalar(3), finch.ConstantScalar(3), finch.ConstantScalar(source)
        )
        assert finch.to_numpy(result).tolist() == expected
