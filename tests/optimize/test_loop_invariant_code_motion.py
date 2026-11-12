from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import (
    Alias,
    Einsum,
    IfElse,
    While,
    FunctionCall,
)
from glam.passes.core_optimize.loop_invariant_code_motion import (
    LoopInvariantCodeMotion,
)
from glam.passes.passes import GlamPassContext

VECTOR = "Tensor(Dense(Element(0.0)))"
MATRIX = "Tensor(Dense(SparseList(Element(0.0))))"


def _move(body: str):
    """The function of body before and after moving its loop invariant
    statements. The function reads the vector A, the matrix G and the scalar
    n, and body may use the vectors B, X and Y, the matrix G_T, and the
    scalars c, m, s and t."""
    function, formats = GlamParser().parse_glam(
        f"function f(A, G, n)\n{body}\nend\n"
        f"A: {VECTOR}\nB: {VECTOR}\nX: {VECTOR}\nY: {VECTOR}\n"
        f"G: {MATRIX}\nG_T: {MATRIX}\n"
        "n: Scalar(0)\nc: Scalar(false)\nm: Scalar(0)\ns: Scalar(0)\nt: Scalar(0)\n"
    )
    context = GlamPassContext(function, formats)
    return function, LoopInvariantCodeMotion().run(function, context)


def _allocations(bodies):
    return [
        body.tns
        for body in bodies
        if isinstance(body, FunctionCall) and body.is_allocation
    ]


def _writes(bodies, alias):
    return [body for body in bodies if isinstance(body, Einsum) and body.tns == alias]


def _loop(bodies):
    return next(body for body in bodies if isinstance(body, While))


X = Alias("X")
G_T = Alias("G_T")


def test_allocation_whose_value_is_not_read_moves_out_of_the_loop():
    _, moved = _move(
        """
        B = Tensor(n[])
        t[] = 0
        while t[] < n[]
            nA0 = size(A, 0)
            X = Tensor(nA0[])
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
    assert bodies[bodies.index(_loop(bodies)) - 1].is_allocation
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
            nB0 = size(B, 0)
            X = Tensor(nB0[])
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


def test_transpose_in_a_branch_moves_out_of_the_loop():
    _, moved = _move(
        """
        t[] = 0
        while t[] < n[]
            c[] = t[] > 1
            if c[]
                nG1 = size(G, 1)
                nG0 = size(G, 0)
                G_T = Tensor(nG1[], nG0[])
                G_T[j, i] = G[i, j]
                nG0 = size(G, 0)
                X = Tensor(nG0[])
                X[j] += A[i] * G_T[j, i]
            end
            t[] = t[] + 1
        end
        """
    )
    bodies = moved.body.bodies
    assert _allocations(bodies) == [G_T, X]
    assert len(_writes(bodies, G_T)) == 1
    branch = next(body for body in _loop(bodies).bodies if isinstance(body, IfElse))
    assert not _writes(branch.if_bodies, G_T)


def test_extents_defined_by_size_queries_move_with_the_allocation():
    _, moved = _move(
        """
        t[] = 0
        while t[] < n[]
            m[] = size(G, 1)
            s[] = size(G, 0)
            G_T = Tensor(m[], s[])
            G_T[j, i] = G[i, j]
            X = Tensor(s[])
            X[j] += A[i] * G_T[j, i]
            t[] = t[] + 1
        end
        """
    )
    bodies = moved.body.bodies
    m, s = Alias("m"), Alias("s")
    # s sizes both allocations, but its definition moves once.
    assert [
        body.tns
        for body in bodies
        if isinstance(body, Einsum)
        or (isinstance(body, FunctionCall) and body.is_allocation)
    ] == [Alias("t"), m, s, G_T, X, G_T]
    loop = _loop(bodies)
    assert not _writes(loop.bodies, m) and not _writes(loop.bodies, s)
    assert _allocations(loop.bodies) == []


def test_copy_in_storage_order_stays():
    function, moved = _move(
        """
        t[] = 0
        while t[] < n[]
            nG0 = size(G, 0)
            nG1 = size(G, 1)
            G_T = Tensor(nG0[], nG1[])
            G_T[i, j] = G[i, j]
            nG0 = size(G, 0)
            X = Tensor(nG0[])
            X[j] += A[i] * G_T[i, j]
            t[] = t[] + 1
        end
        """
    )
    assert len(_writes(_loop(moved.body.bodies).bodies, G_T)) == 1


def test_transpose_of_what_the_loop_defines_stays():
    _, moved = _move(
        """
        nA0 = size(A, 0)
        Y = Tensor(nA0[])
        t[] = 0
        while t[] < n[]
            nA0 = size(A, 0)
            X = Tensor(nA0[])
            X[i] = Y[i]
            nG1 = size(G, 1)
            nG0 = size(G, 0)
            G_T = Tensor(nG1[], nG0[])
            G_T[j, i] = G[i, j]
            G[i, j] = G_T[j, i]
            Y[j] += A[i] * G[i, j]
            t[] = t[] + 1
        end
        """
    )
    assert _writes(_loop(moved.body.bodies).bodies, G_T)


def test_transpose_whose_alias_the_loop_redefines_stays():
    _, moved = _move(
        """
        nG1 = size(G, 1)
        nG0 = size(G, 0)
        G_T = Tensor(nG1[], nG0[])
        t[] = 0
        while t[] < n[]
            G_T[j, i] = G[i, j]
            nA0 = size(A, 0)
            X = Tensor(nA0[])
            X[j] += A[i] * G_T[j, i]
            G_T[j, i] = G_T[j, i] * 2.0
            t[] = t[] + 1
        end
        """
    )
    assert len(_writes(_loop(moved.body.bodies).bodies, G_T)) == 2


def test_elementwise_map_of_invariants_moves_out_of_the_loop():
    _, moved = _move(
        """
        t[] = 0
        while t[] < n[]
            nG0 = size(G, 0)
            nG1 = size(G, 1)
            G_T = Tensor(nG0[], nG1[])
            G_T[i, j] = G[i, j] != 0.0
            nG0 = size(G, 0)
            X = Tensor(nG0[])
            X[j] += A[i] * G_T[i, j]
            t[] = t[] + 1
        end
        """
    )
    bodies = moved.body.bodies
    assert len(_writes(bodies, G_T)) == 1
    assert not _writes(_loop(bodies).bodies, G_T)


def test_elementwise_map_of_what_the_loop_defines_stays():
    _, moved = _move(
        """
        nA0 = size(A, 0)
        Y = Tensor(nA0[])
        t[] = 0
        while t[] < n[]
            nA0 = size(A, 0)
            X = Tensor(nA0[])
            X[i] = Y[i] != 0.0
            Y[i] += X[i]
            t[] = t[] + 1
        end
        """
    )
    assert _writes(_loop(moved.body.bodies).bodies, X)
