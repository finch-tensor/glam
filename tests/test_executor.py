import finch
import numpy as np
import pytest

import glam.executor as executor_module
from glam.ir import assembly_nodes as asm
from glam.ir.core_nodes import (
    Access,
    Alias,
    Einsum,
    IndexAssign,
    Initialize,
    Return,
    While,
)
from glam.executor import GlamExecutor
from glam.interpreter import GlamInterpreter
from glam.ir.formats import level_names, scalar

INF = np.inf


BELLMAN_FORD = """
    function bellman_ford(G, source, max_iter)
        D = Tensor(size(G, 0))
        D[source[]] = 0.0
        t[] = 0
        while t[] < max_iter[]
            D[j] min= D[i] + G[i, j]
            t[] = t[] + 1
        end
        return D
    end

    G = Tensor(Dense(Dense(Element(0.0))))
    source = Tensor(Element(0))
    max_iter = Tensor(Element(0))
    D = Tensor(Dense(Element(Inf)))
    t = Tensor(Element(0))
    """


def _graph():
    return finch.asarray(
        np.array([[0.0, 1.0, 4.0], [INF, 0.0, 2.0], [INF, INF, 0.0]])
    )


def test_executor_groups_bellman_ford_into_kernel_blocks(monkeypatch):
    expected = object()
    received = {}

    class Interpreter(GlamInterpreter):
        def __call__(self, compiled, *args):
            received["program"] = compiled
            received["args"] = args
            return expected

    monkeypatch.setattr(executor_module, "GlamInterpreter", Interpreter)
    executor = GlamExecutor(BELLMAN_FORD)
    arguments = (_graph(), scalar(0), scalar(3))

    assert executor(*arguments) is expected
    assert received["args"] == arguments

    *initialization, loop, return_ = executor.core_program.body.bodies
    assert isinstance(initialization[0], Einsum)
    assert isinstance(initialization[1], Initialize)
    assert isinstance(initialization[2], IndexAssign)
    assert isinstance(loop, While)
    assert isinstance(loop.cond, Access)
    assert isinstance(return_, Return)
    # Initializations are interpreted, while the index assignment and the
    # Einsums after it are compiled to one kernel, as are those in the loop.
    # The size the first initialization takes is computed by a kernel.
    before, init, assign, assembly_loop, assembly_return = received[
        "program"
    ].bodies
    assert isinstance(before, asm.OpaqueFinchKernel)
    assert isinstance(init, asm.Initialize)
    assert isinstance(assign, asm.OpaqueFinchKernel)
    assert assembly_loop.cond == loop.cond.tns
    assert any(isinstance(body, asm.OpaqueFinchKernel) for body in assembly_loop.bodies)
    assert assembly_return == asm.Return(return_.args)


def test_executor_initializes_tensors_with_their_format():
    executor = GlamExecutor(
        """
        function f(n)
            values = Tensor(n[] + 1)
            values[0] = 1.0
            return values
        end

        n = Tensor(Element(0))
        values = Tensor(Dense(Element(2.0)))
        """
    )

    result = executor(scalar(3))
    assert finch.to_numpy(result).tolist() == [1.0, 2.0, 2.0, 2.0]
    assert result.ftype.fill_value.value == 2.0


def test_executor_assigns_at_computed_positions():
    executor = GlamExecutor(
        """
        function f(A, k)
            B = Tensor(size(A, 0))
            B[i] = A[i] + 1.0
            B[k[] + 1] = k[] * 10.0
            return B
        end

        A = Tensor(Dense(Element(0.0)))
        k = Tensor(Element(0))
        B = Tensor(Dense(Element(0.0)))
        """
    )

    result = executor(finch.asarray(np.array([1.0, 2.0, 3.0])), scalar(0))
    assert finch.to_numpy(result).tolist() == [2.0, 0.0, 4.0]


def test_executor_leaves_assigned_arguments_unchanged():
    executor = GlamExecutor(
        """
        function f(A)
            A[2] = 1.0
            return A
        end

        A = Tensor(Dense(Element(0.0)))
        """
    )
    argument = finch.asarray(np.zeros(3))

    result = executor(argument)
    assert finch.to_numpy(result).tolist() == [0.0, 0.0, 1.0]
    assert finch.to_numpy(argument).tolist() == [0.0, 0.0, 0.0]


def test_executor_compiles_the_program_once():
    executor = GlamExecutor(
        """
        function f(A, B)
            C[] = 0
            C[] = A[] + B[]
            return C
        end

        A = Tensor(Element(0))
        B = Tensor(Element(0))
        C = Tensor(Element(0))
        """
    )

    compiled = executor.compiled
    assert executor(scalar(1), scalar(2)).item() == 3
    assert executor(scalar(3), scalar(4)).item() == 7
    # The program is compiled once, before its calls.
    assert executor.compiled is compiled


@pytest.mark.parametrize("optimize", (False, True))
@pytest.mark.parametrize(
    "source, expected", ((0, [0.0, 1.0, 3.0]), (1, [INF, 0.0, 2.0]))
)
def test_executor_runs_bellman_ford_with_compiled_blocks(optimize, source, expected):
    executor = GlamExecutor(BELLMAN_FORD, optimize=optimize)

    result = executor(_graph(), scalar(source), scalar(3))
    assert finch.to_numpy(result).tolist() == expected


def test_executor_rejects_arguments_of_other_shapes():
    executor = GlamExecutor(BELLMAN_FORD)

    # G is declared as a matrix.
    with pytest.raises(TypeError, match="G must have 2 dimensions"):
        executor(finch.asarray(np.zeros(3)), scalar(0), scalar(3))
    # max_iter is declared as a scalar.
    with pytest.raises(TypeError, match="max_iter must have 0 dimensions"):
        executor(_graph(), scalar(0), finch.asarray(np.zeros(3)))
    with pytest.raises(TypeError, match="expects 3 arguments"):
        executor(_graph())


def test_executor_rejects_scalars_of_other_formats():
    executor = GlamExecutor(BELLMAN_FORD)

    # max_iter is declared with fill 0, which a Scalar does not have.
    with pytest.raises(TypeError, match="max_iter must have format"):
        executor(_graph(), scalar(0), finch.Scalar(3))
    with pytest.raises(TypeError, match="max_iter must have format"):
        executor(_graph(), scalar(0), scalar(3.0))


def test_executor_runs_in_place_updates():
    executor = GlamExecutor(
        """
        function f(D, G)
            relaxed = Tensor(size(G, 1))
            relaxed[j] min= D[i] + G[i, j]
            D[j] min= relaxed[j]
            return D
        end

        D = Tensor(Dense(Element(0.0)))
        G = Tensor(Dense(Dense(Element(0.0))))
        relaxed = Tensor(Dense(Element(Inf)))
        """
    )
    D = finch.asarray(np.array([0.0, INF, INF]))

    assert finch.to_numpy(executor(D, _graph())).tolist() == [0.0, 1.0, 4.0]
    assert any(
        isinstance(body, Einsum) and body.is_inplace
        for body in executor.core_program.body.bodies
    )
    assert finch.to_numpy(D).tolist() == [0.0, INF, INF]


def test_executor_reduces_from_the_identity_of_the_op():
    executor = GlamExecutor(
        """
        function f(A)
            s[] = 10
            s[] += A[i]
            return s
        end

        A = Tensor(Dense(Element(0)))
        s = Tensor(Element(0))
        """
    )
    # s starts from 0, the identity of +, rather than its fill.
    assert executor(finch.asarray(np.array([1, 2, 3]))).item() == 6


REACHABLE = """
function reachable(G, steps)
    reached = Tensor(size(G, 0))
    reached[0] = true
    t[] = 0
    while t[] < steps[]
        reached[j] or= reached[i] and G[i, j]
        t[] = t[] + 1
    end
    return reached
end

G = Tensor(Dense(Dense(Element(false))))
steps = Tensor(Element(0))
t = Tensor(Element(0))
"""


@pytest.mark.parametrize("level", ("Dense", "SparseByteMap"))
def test_executor_runs_a_program_under_different_formats(level):
    # Only the declaration of reached changes.
    executor = GlamExecutor(f"{REACHABLE}reached = Tensor({level}(Element(false)))\n")
    G = finch.asarray(np.array([[False, True, False], [False, False, True], [False] * 3]))

    result = executor(G, scalar(1))

    assert finch.to_numpy(result).tolist() == [False, True, False]
    assert level_names(executor.formats[Alias("reached")]) == (level,)


def test_executor_assigns_scalar_expressions_at_scalar_positions():
    executor = GlamExecutor(
        """
        function f(n, v)
            values = Tensor(n[])
            values[n[] - 1] = v[] * 2.0
            values[0] = v[]
            return values
        end

        n = Tensor(Element(0))
        v = Tensor(Element(0.0))
        values = Tensor(Dense(Element(0.0)))
        """
    )

    result = executor(scalar(3), scalar(1.5))
    assert finch.to_numpy(result).tolist() == [1.5, 0.0, 3.0]


def test_executor_reads_sizes_as_values_in_kernels():
    executor = GlamExecutor(
        """
        function f(A)
            B = Tensor(size(A, 0), size(A, 1))
            B[i, j] = A[i, j] * size(A, 1) + size(A, 0)
            return B
        end

        A = Tensor(Dense(Dense(Element(0.0))))
        B = Tensor(Dense(Dense(Element(0.0))))
        """
    )
    # A is not square, so sizes read from the wrong mode give other values.
    A = np.arange(12, dtype=np.float64).reshape(3, 4)

    assert finch.to_numpy(executor(finch.asarray(A))).tolist() == (A * 4 + 3).tolist()


def test_executor_assigns_sizes_to_scalars():
    executor = GlamExecutor(
        """
        function f(A)
            s[] = size(A, 0) * 10 + size(A, 1)
            return s
        end

        A = Tensor(Dense(Dense(Element(0.0))))
        s = Tensor(Element(0))
        """
    )

    assert executor(finch.asarray(np.zeros((3, 4)))).item() == 34
