import finch
import numpy as np
from finch.algebra import StaticFill

import glam.executor as executor_module
from glam.ir import assembly_nodes as asm
from glam.ir.core_nodes import Access, Einsum, InplaceEinsum, Return, While
from glam.executor import GlamExecutor
from glam.interpreter import GlamInterpreter


def test_executor_groups_bellman_ford_into_kernel_blocks(monkeypatch):
    expected = object()
    received = {}

    class Interpreter(GlamInterpreter):
        def __call__(self, compiled, *args):
            received["program"] = compiled
            received["args"] = args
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

    # Blocks are compiled before they are interpreted, so G must be a matrix.
    arguments = (
        finch.asarray(np.zeros((3, 3))),
        *(finch.Scalar(value) for value in range(1, 4)),
    )

    assert executor(*arguments) is expected
    assert received["args"] == arguments

    full_initialization, source_shape_initialization, *initialization, loop, return_ = (
        executor.core_program.body.bodies
    )
    assert isinstance(full_initialization, Einsum)
    assert isinstance(source_shape_initialization, Einsum)
    assert isinstance(loop, While)
    assert isinstance(loop.cond, Access)
    assert isinstance(return_, Return)
    # The Einsums before the loop and those in it are each compiled to a
    # kernel before the program is interpreted.
    full, source_shape, before, assembly_loop, assembly_return = received[
        "program"
    ].bodies
    assert isinstance(full, asm.EagerStatement)
    assert isinstance(source_shape, asm.EagerStatement)
    assert isinstance(before, asm.OpaqueFinchKernel)
    assert assembly_loop.cond == loop.cond.tns
    (kernel,) = assembly_loop.bodies
    assert isinstance(kernel, asm.OpaqueFinchKernel)
    assert assembly_return == asm.Return(return_.args)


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
    assert full_result.ftype.fill_value == StaticFill(2.0)


def test_executor_reuses_the_program_across_calls():
    executor = GlamExecutor(
        """
        function f(A, B)
            C[] = A[] + B[]
            return C
        end
        """
    )

    assert executor(finch.Scalar(1), finch.Scalar(2)).item() == 3
    (compiled,) = executor.compiled_cache.values()
    assert executor(finch.Scalar(3), finch.Scalar(4)).item() == 7
    # Arguments of the same formats run the program compiled for the first.
    assert tuple(executor.compiled_cache.values()) == (compiled,)


def test_executor_runs_bellman_ford_with_compiled_blocks():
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


def test_executor_folds_reductions_into_in_place_updates():
    executor = GlamExecutor(
        """
        function f(D, G)
            relaxed[j] min= D[i] + G[i, j]
            D[j] = min(D[j], relaxed[j])
            return D
        end
        """
    )
    inf = np.inf
    D = finch.asarray(np.array([0.0, inf, inf]))
    G = finch.asarray(np.array([[0.0, 1.0, 4.0], [inf, 0.0, 2.0], [inf, inf, 0.0]]))

    assert finch.to_numpy(executor(D, G)).tolist() == [0.0, 1.0, 4.0]
    assert any(
        isinstance(body, InplaceEinsum) for body in executor.core_program.body.bodies
    )
    assert finch.to_numpy(D).tolist() == [0.0, inf, inf]
