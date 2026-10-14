from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import Alias, Allocation, While
from glam.passes.core_optimize.tensor_alloc_code_motion import TensorAllocCodeMotion
from glam.passes.passes import GlamPassContext

VECTOR = "Tensor(Dense(Element(0.0)))"


def _move(body: str):
    """The function of body before and after moving its allocations. The
    function reads the vector A and the scalar n, and body may use the
    vectors B and X and the scalars m, s and t."""
    function, formats = GlamParser().parse_glam(
        f"function f(A, n)\n{body}\nend\n"
        f"A = {VECTOR}\nB = {VECTOR}\nX = {VECTOR}\n"
        "n = Scalar(0)\nm = Scalar(0)\ns = Scalar(0)\nt = Scalar(0)\n"
    )
    context = GlamPassContext(function, formats)
    return function, TensorAllocCodeMotion().run(function, context)


def _allocations(bodies):
    return [body.tns for body in bodies if isinstance(body, Allocation)]


def _loop(bodies):
    return next(body for body in bodies if isinstance(body, While))


X = Alias("X")


def test_allocation_whose_value_is_not_read_moves_out_of_the_loop():
    _, moved = _move(
        """
        B = Tensor(n[])
        t[] = 0
        while t[] < n[]
            X = Tensor(size(A, 0))
            X[i] = A[i]
            B[i] = X[i]
            t[] = t[] + 1
        end
        return B
        """
    )
    bodies = moved.body.bodies
    assert _allocations(bodies) == [Alias("B"), X]
    # The allocation is moved right before the loop.
    assert isinstance(bodies[bodies.index(_loop(bodies)) - 1], Allocation)
    assert _allocations(_loop(bodies).bodies) == []


def test_allocation_moves_out_of_nested_loops():
    _, moved = _move(
        """
        B = Tensor(n[])
        s[] = 0
        while s[] < n[]
            t[] = 0
            while t[] < n[]
                X = Tensor(n[])
                X[i] = A[i]
                B[i] = X[i]
                t[] = t[] + 1
            end
            s[] = s[] + 1
        end
        return B
        """
    )
    bodies = moved.body.bodies
    assert _allocations(bodies) == [Alias("B"), X]
    outer = _loop(bodies)
    assert _allocations(outer.bodies) == []
    assert _allocations(_loop(outer.bodies).bodies) == []


def test_allocation_read_by_the_loop_alone_moves_out_of_the_loop():
    _, moved = _move(
        """
        B = Tensor(n[])
        t[] = 0
        while t[] < n[]
            X = Tensor(n[])
            B[i] = X[i]
            t[] = t[] + 1
        end
        return B
        """
    )
    assert _allocations(moved.body.bodies) == [Alias("B"), X]


def test_allocation_with_extents_written_in_the_loop_stays():
    function, moved = _move(
        """
        B = Tensor(n[])
        m[] = 1
        t[] = 0
        while t[] < n[]
            X = Tensor(m[])
            X[i] = A[i]
            B[i] = X[i]
            m[] = m[] + 1
            t[] = t[] + 1
        end
        return B
        """
    )
    assert moved == function


def test_allocation_sized_by_a_tensor_allocated_in_the_loop_stays():
    function, moved = _move(
        """
        t[] = 0
        while t[] < n[]
            B = Tensor(n[])
            B[i] += A[i]
            X = Tensor(size(B, 0))
            X[i] = B[i]
            t[] = t[] + 1
        end
        return B
        """
    )
    assert moved == function


def test_allocation_live_entering_the_loop_stays():
    # X is read after the loop, so the loop must not overwrite it when it
    # runs no iteration.
    function, moved = _move(
        """
        X = Tensor(n[])
        X[i] = A[i]
        t[] = 0
        while t[] < n[]
            X = Tensor(n[])
            X[i] = A[i]
            t[] = t[] + 1
        end
        return X
        """
    )
    assert _allocations(_loop(moved.body.bodies).bodies) == [X]


def test_allocation_whose_value_is_updated_in_the_loop_stays():
    function, moved = _move(
        """
        B = Tensor(n[])
        t[] = 0
        while t[] < n[]
            X = Tensor(n[])
            X[i] += A[i]
            B[i] = X[i]
            t[] = t[] + 1
        end
        return B
        """
    )
    assert moved == function
