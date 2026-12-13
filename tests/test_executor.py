import finch
import numpy as np
import pytest
import scipy.sparse as sp
from finch.compile_jl.julia import jl

from glam.ir import assembly_nodes as asm
from glam.ir.core_nodes import (
    Access,
    Alias,
    Einsum,
    Literal,
    Return,
    While,
    FunctionCall,
)
from glam.executor import (
    ACTIVE_SET,
    DELTA_STEP,
    PUSH_PULL,
    GlamExecutor,
    parse_optimizations,
)
from glam.ir.formats import fiber_ftype, level_names, scalar

INF = np.inf


BELLMAN_FORD = """
    function bellman_ford(G, source, max_iter)
        nG0 = size(G, 0)
        D = Tensor(nG0)
        D[source[]] = 0.0
        t[] = 0
        while (t[] < max_iter[])
            D[j] min= D[i] + G[i, j]
            t[] = t[] + 1
        end
        return D
    end

    G: Tensor(Dense(Dense(Element(0.0))))
    source: Scalar(0)
    max_iter: Scalar(0)
    D: Tensor(Dense(Element(Inf)))
    t: Scalar(0)
    nG0: Scalar(0)
    """


def _graph():
    return finch.asarray(
        np.array([[0.0, 1.0, 4.0], [INF, 0.0, 2.0], [INF, INF, 0.0]])
    )


def test_executor_groups_bellman_ford_into_kernel_blocks():
    executor = GlamExecutor(BELLMAN_FORD)

    *initialization, loop, return_ = executor.core_program.body.bodies
    assert isinstance(initialization[0], FunctionCall)
    assert initialization[0].name == Literal("size")
    assert initialization[1].is_allocation
    assert initialization[2].is_store
    assert isinstance(loop, While)
    assert isinstance(loop.cond, Access)
    assert isinstance(return_, Return)
    # Initializations stay outside of kernels, while the index assignment and
    # the Einsums after it are compiled to one kernel, as are those in the
    # loop. The size the first initialization takes is computed by glam_size.
    size, init, assign, assembly_loop, assembly_return = executor.compiled.bodies
    assert isinstance(size, asm.Construct) and size.kernel == "glam_size"
    assert isinstance(init, asm.Construct) and init.kernel == asm.ALLOCATE
    assert isinstance(assign, asm.OpaqueFinchKernel)
    assert assembly_loop.cond == loop.cond.tns
    assert any(isinstance(body, asm.OpaqueFinchKernel) for body in assembly_loop.bodies)
    assert assembly_return == asm.Return(return_.args)


def test_executor_initializes_tensors_with_their_format():
    executor = GlamExecutor(
        program=
        """
        function f(n)
            m[] = n[] + 1
            values = Tensor(m)
            values[0] = 1.0
            return values
        end

        n: Scalar(0)
        m: Scalar(0)
        values: Tensor(Dense(Element(2.0)))
        """
    )

    result = executor({"n": [scalar(3)]})
    assert finch.to_numpy(result).tolist() == [1.0, 2.0, 2.0, 2.0]
    assert result.ftype.fill_type.value == 2.0


def test_executor_assigns_at_computed_positions():
    executor = GlamExecutor(
        program=
        """
        function f(A, k)
            nA0 = size(A, 0)
            B = Tensor(nA0)
            B[i] = A[i] + 1.0
            B[k[] + 1] = k[] * 10.0
            return B
        end

        A: Tensor(Dense(Element(0.0)))
        k: Scalar(0)
        B: Tensor(Dense(Element(0.0)))
        nA0: Scalar(0)
        """
    )

    result = executor({"A": [finch.asarray(np.array([1.0, 2.0, 3.0]))], "k": [scalar(0)]})
    assert finch.to_numpy(result).tolist() == [2.0, 0.0, 4.0]


def test_executor_assigns_to_arguments():
    executor = GlamExecutor(
        program=
        """
        function f(A)
            A[2] = 1.0
            return A
        end

        A: Tensor(Dense(Element(0.0)))
        """
    )
    argument = finch.asarray(np.zeros(3))

    result = executor({"A": [argument]})
    assert finch.to_numpy(result).tolist() == [0.0, 0.0, 1.0]


def test_executor_compiles_the_program_once():
    executor = GlamExecutor(
        program=
        """
        function f(A, B)
            C[] = 0
            C[] = A[] + B[]
            return C
        end

        A: Scalar(0)
        B: Scalar(0)
        C: Scalar(0)
        """
    )

    compiled = executor.compiled
    assert executor({"A": [scalar(1)], "B": [scalar(2)]}).item() == 3
    assert executor({"A": [scalar(3)], "B": [scalar(4)]}).item() == 7
    # The program is compiled once, before its calls.
    assert executor.compiled is compiled


@pytest.mark.parametrize(
    "optimize", ("", "active-set", "push-pull", "active-set, push-pull", "all")
)
@pytest.mark.parametrize(
    "source, expected", ((0, [0.0, 1.0, 3.0]), (1, [INF, 0.0, 2.0]))
)
def test_executor_runs_bellman_ford_with_compiled_blocks(optimize, source, expected):
    executor = GlamExecutor(
        program=BELLMAN_FORD, optimize=optimize)

    result = executor(
        {"G": [_graph()], "source": [scalar(source)], "max_iter": [scalar(3)]}
    )
    assert finch.to_numpy(result).tolist() == expected


ARGMIN = """
    function argmin(G, D)
        nG0 = size(G, 0)
        P = Tensor(nG0)
        P[j] argmin= G[i, j] + D[i]
        return P
    end

    G: Tensor(Dense(Dense(Element(0.0))))
    D: Tensor(Dense(Element(0.0)))
    P: Tensor(Dense(Element(-1)))
    nG0: Scalar(0)
    """


def test_executor_runs_argmin():
    G = np.array([[1.0, 3.0, INF], [0.0, 0.0, INF], [2.0, INF, INF]])
    D = np.array([0.0, 1.0, 0.0])
    executor = GlamExecutor(ARGMIN)

    result = executor({"G": [finch.asarray(G)], "D": [finch.asarray(D)]})
    # Ties take the first index, and columns with no finite value keep the fill.
    assert finch.to_numpy(result).tolist() == [0, 1, -1]


DIAGONAL = """
    function f(G)
        nG0 = size(G, 0)
        I = diagonal(nG0)
        return I
    end

    G: Tensor(Dense(Dense(Element(0.0))))
    I: Tensor(Dense(SparseList(Element(false))))
    nG0: Scalar(0)
    """


def test_executor_runs_diagonal():
    executor = GlamExecutor(DIAGONAL)

    for n in (3, 5):
        result = executor({"G": [finch.asarray(np.zeros((n, n)))]})
        assert np.array_equal(_from_julia(result), np.eye(n, dtype=bool))


OUTDEGREE = """
    function f(G)
        d = outdegree(G)
        return d
    end

    G: Tensor(Dense(SparseList(Element(false))))
    d: Tensor(Dense(Element(0.0)))
    """


def test_executor_runs_outdegree():
    # Row 1 stores nothing, so its out-degree is 0.
    dense = np.array(
        [[False, True, True, False], [False] * 4, [True] * 4, [False, False, True, False]]
    )
    mat = sp.csr_matrix(dense)
    mat.indices = mat.indices.astype(np.int64)
    mat.indptr = mat.indptr.astype(np.int64)
    executor = GlamExecutor(OUTDEGREE)

    result = executor({"G": [finch.FiberTensor.from_scipy_csr(mat)]})
    assert finch.to_numpy(result).tolist() == [2.0, 0.0, 4.0, 1.0]


MASKED_ARGMIN = """
    function argmin(G, D)
        nG0 = size(G, 0)
        I = diagonal(nG0)
        P = Tensor(nG0)
        P[j] argmin= D[i] + where(I[i, j], Inf, G[i, j])
        return P
    end

    G: Tensor(Dense(Dense(Element(0.0))))
    D: Tensor(Dense(Element(0.0)))
    I: Tensor(Dense(SparseList(Element(false))))
    P: Tensor(Dense(Element(-1)))
    nG0: Scalar(0)
    """


def test_executor_runs_argmin_masked_by_a_diagonal():
    # Each node ties with itself through the zero diagonal, which the mask skips.
    G = np.array([[0.0, 1.0, INF], [INF, 0.0, 2.0], [INF, INF, 0.0]])
    D = np.array([0.0, 1.0, 3.0])
    executor = GlamExecutor(MASKED_ARGMIN)

    result = executor({"G": [finch.asarray(G)], "D": [finch.asarray(D)]})
    assert finch.to_numpy(result).tolist() == [-1, 0, 1]


def test_executor_rejects_arguments_of_other_shapes():
    executor = GlamExecutor(BELLMAN_FORD)

    # G is declared as a matrix.
    with pytest.raises(TypeError, match="G must have 2 dimensions"):
        executor(
            {
                "G": [finch.asarray(np.zeros(3))],
                "source": [scalar(0)],
                "max_iter": [scalar(3)],
            }
        )
    # max_iter is declared as a scalar.
    with pytest.raises(TypeError, match="max_iter must have 0 dimensions"):
        executor(
            {
                "G": [_graph()],
                "source": [scalar(0)],
                "max_iter": [finch.asarray(np.zeros(3))],
            }
        )
    with pytest.raises(TypeError, match="expects a dict of the arguments"):
        executor({"G": [_graph()]})


def test_executor_rejects_scalars_of_other_formats():
    executor = GlamExecutor(BELLMAN_FORD)

    # max_iter is declared with fill 0, which a Scalar does not have.
    with pytest.raises(TypeError, match="max_iter must have format"):
        executor(
            {"G": [_graph()], "source": [scalar(0)], "max_iter": [finch.Scalar(3)]}
        )
    with pytest.raises(TypeError, match="max_iter must have format"):
        executor(
            {"G": [_graph()], "source": [scalar(0)], "max_iter": [scalar(3.0)]}
        )


def test_executor_runs_in_place_updates():
    executor = GlamExecutor(
        program=
        """
        function f(D, G)
            nG1 = size(G, 1)
            relaxed = Tensor(nG1)
            relaxed[j] min= D[i] + G[i, j]
            D[j] min= relaxed[j]
            return D
        end

        D: Tensor(Dense(Element(0.0)))
        G: Tensor(Dense(Dense(Element(0.0))))
        relaxed: Tensor(Dense(Element(Inf)))
        nG1: Scalar(0)
        """
    )
    D = finch.asarray(np.array([0.0, INF, INF]))

    assert finch.to_numpy(executor({"D": [D], "G": [_graph()]})).tolist() == [0.0, 1.0, 4.0]
    assert any(
        isinstance(body, Einsum) and body.is_inplace
        for body in executor.core_program.body.bodies
    )


def test_executor_reduces_from_the_identity_of_the_op():
    executor = GlamExecutor(
        program=
        """
        function f(A)
            s[] = 10
            s[] += A[i]
            return s
        end

        A: Tensor(Dense(Element(0)))
        s: Scalar(0)
        """
    )
    # s starts from 0, the identity of +, rather than its fill.
    assert executor({"A": [finch.asarray(np.array([1, 2, 3]))]}).item() == 6


REACHABLE = """
function reachable(G, steps)
    nG0 = size(G, 0)
    reached = Tensor(nG0)
    reached[0] = true
    t[] = 0
    while (t[] < steps[])
        reached[j] or= reached[i] and G[i, j]
        t[] = t[] + 1
    end
    return reached
end

G: Tensor(Dense(Dense(Element(false))))
steps: Scalar(0)
t: Scalar(0)
nG0: Scalar(0)
"""


@pytest.mark.parametrize("level", ("Dense", "SparseByteMap"))
def test_executor_runs_a_program_under_different_formats(level):
    # Only the declaration of reached changes.
    executor = GlamExecutor(
        program=f"{REACHABLE}reached: Tensor({level}(Element(false)))\n")
    G = finch.asarray(np.array([[False, True, False], [False, False, True], [False] * 3]))

    result = executor({"G": [G], "steps": [scalar(1)]})

    assert finch.to_numpy(result).tolist() == [False, True, False]
    assert level_names(executor.formats[Alias("reached")]) == (level,)


def test_executor_assigns_scalar_expressions_at_scalar_positions():
    executor = GlamExecutor(
        program=
        """
        function f(n, v)
            values = Tensor(n)
            values[n[] - 1] = v[] * 2.0
            values[0] = v[]
            return values
        end

        n: Scalar(0)
        v: Scalar(0.0)
        values: Tensor(Dense(Element(0.0)))
        """
    )

    result = executor({"n": [scalar(3)], "v": [scalar(1.5)]})
    assert finch.to_numpy(result).tolist() == [1.5, 0.0, 3.0]


def test_executor_reads_sizes_as_values_in_kernels():
    executor = GlamExecutor(
        program=
        """
        function f(A)
            nA0 = size(A, 0)
            nA1 = size(A, 1)
            B = Tensor(nA0, nA1)
            B[i, j] = A[i, j] * nA1[] + nA0[]
            return B
        end

        A: Tensor(Dense(Dense(Element(0.0))))
        B: Tensor(Dense(Dense(Element(0.0))))
        nA0: Scalar(0)
        nA1: Scalar(0)
        """
    )
    # A is not square, so sizes read from the wrong mode give other values.
    A = np.arange(12, dtype=np.float64).reshape(3, 4)

    assert finch.to_numpy(executor({"A": [finch.asarray(A)]})).tolist() == (A * 4 + 3).tolist()


def test_executor_assigns_sizes_to_scalars():
    executor = GlamExecutor(
        program=
        """
        function f(A)
            nA0 = size(A, 0)
            nA1 = size(A, 1)
            s[] = nA0[] * 10 + nA1[]
            return s
        end

        A: Tensor(Dense(Dense(Element(0.0))))
        s: Scalar(0)
        nA0: Scalar(0)
        nA1: Scalar(0)
        """
    )

    assert executor({"A": [finch.asarray(np.zeros((3, 4)))]}).item() == 34


@pytest.mark.parametrize(
    "statement, expected",
    (
        ("C[i, j] = -1", [[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]),
        ("C[i, j] = 2.5", [[2.5, 2.5, 2.5], [2.5, 2.5, 2.5]]),
        ("C[i, j] = 0.0", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    ),
)
def test_executor_runs_tensor_value_inits_over_the_shape_of_the_tensor(
    statement, expected
):
    executor = GlamExecutor(
        program=f"""
        function f(A)
            nA0 = size(A, 0)
            C = Tensor(nA0, 3)
            {statement}
            return C
        end

        A: Tensor(Dense(Element(0.0)))
        C: Tensor(Dense(Dense(Element(0.0))))
        nA0: Scalar(0)
        """,
    )
    A = np.array([1.0, 2.0])

    assert finch.to_numpy(executor({"A": [finch.asarray(A)]})).tolist() == expected


def _csr(dense):
    """A Dense(SparseList) tensor of the rows of dense."""
    mat = sp.csr_matrix(dense)
    mat.indices = mat.indices.astype(np.int64)
    mat.indptr = mat.indptr.astype(np.int64)
    return finch.FiberTensor.from_scipy_csr(mat)


def _from_julia(tns):
    # Julia orders the dimensions of the tensor in reverse.
    return np.asarray(jl.Array(tns.raw_julia_obj)).T


NON_SQUARE = np.array(
    [[0.0, 1.0, 0.0, 2.0], [3.0, 0.0, 0.0, 0.0], [0.0, 0.0, 4.0, 5.0]]
)


def test_executor_transposes_outside_of_kernels():
    executor = GlamExecutor(
        program=
        """
        function f(G)
            G_T = transpose(G)
            return G_T
        end

        G: Tensor(Dense(SparseList(Element(0.0))))
        G_T: Tensor(Dense(SparseList(Element(0.0))))
        """
    )

    # The provided transpose is looked up outside of kernels, and otherwise
    # copied in a kernel.
    (lookup, branch, _) = executor.compiled.bodies
    perm = (Literal(1), Literal(0))
    assert lookup == asm.Construct(
        lookup.tns, lookup.ftype, "glam_has_transpose", (Alias("G"), *perm)
    )
    (transpose,) = branch.if_bodies
    assert transpose == asm.Construct(
        Alias("G_T"), transpose.ftype, "glam_transpose", (Alias("G"), *perm)
    )
    np.testing.assert_array_equal(_from_julia(executor({"G": [_csr(NON_SQUARE)]})), NON_SQUARE.T)


def test_executor_hoists_transposes_out_of_loops():
    executor = GlamExecutor(
        program=
        """
        function f(G, n)
            nG1 = size(G, 1)
            nG0 = size(G, 0)
            H = Tensor(nG1, nG0)
            t[] = 0
            while (t[] < n[])
                G_T = transpose(G)
                H[i, j] = H[i, j] + G_T[i, j]
                t[] = t[] + 1
            end
            return H
        end

        G: Tensor(Dense(SparseList(Element(0.0))))
        G_T: Tensor(Dense(SparseList(Element(0.0))))
        H: Tensor(Dense(Dense(Element(0.0))))
        n: Scalar(0)
        t: Scalar(0)
        nG1: Scalar(0)
        nG0: Scalar(0)
        """
    )

    calls = [
        body
        for body in executor.compiled.bodies
        if isinstance(body, asm.Construct) and body.kernel != asm.ALLOCATE
    ]
    # Only the sizes of G and the check for its transpose stay outside of the
    # loop, and no transpose is computed in it.
    assert [call.kernel for call in calls] == [
        "glam_size", "glam_size", "glam_has_transpose"
    ]
    result = executor({"G": [_csr(NON_SQUARE)], "n": [scalar(3)]})
    np.testing.assert_array_equal(finch.to_numpy(result), 3.0 * NON_SQUARE.T)


def test_executor_transposes_dense_matrices_in_kernels():
    executor = GlamExecutor(
        program=
        """
        function f(G)
            nG1 = size(G, 1)
            nG0 = size(G, 0)
            G_T = Tensor(nG1, nG0)
            G_T[i, j] = G[j, i]
            return G_T
        end

        G: Tensor(Dense(Dense(Element(0.0))))
        G_T: Tensor(Dense(Dense(Element(0.0))))
        nG1: Scalar(0)
        nG0: Scalar(0)
        """
    )

    assert len(list(asm.kernels(executor.compiled))) == 1
    result = executor({"G": [finch.asarray(NON_SQUARE)]})
    np.testing.assert_array_equal(finch.to_numpy(result), NON_SQUARE.T)


def test_executor_stages_a_transposing_write_into_a_sparse_list():
    executor = GlamExecutor(
        program=
        """
        function f(G)
            nG1 = size(G, 1)
            nG0 = size(G, 0)
            G_T = Tensor(nG1, nG0)
            G_T[i, j] = G[j, i]
            return G_T
        end

        G: Tensor(Dense(SparseList(Element(0.0))))
        G_T: Tensor(Dense(SparseList(Element(0.0))))
        nG1: Scalar(0)
        nG0: Scalar(0)
        """
    )

    result = executor({"G": [_csr(NON_SQUARE)]})
    np.testing.assert_array_equal(_from_julia(result), NON_SQUARE.T)


def test_executor_counts_dimension_sizes_outside_of_kernels():
    # NON_SQUARE stores 5 entries in G, 5 / 3 per each of its 3 rows. F
    # stores the 4 columns of G, each of which has an entry, and the dense D
    # stores all 3 of its entries.
    executor = GlamExecutor(
        program=
        """
        function f(G)
            nG1 = size(G, 1)
            nG0 = size(G, 0)
            F = Tensor(nG1)
            F[j] or= G[i, j]
            D = Tensor(nG0)
            stored_G = stored(G)
            stored_F = stored(F)
            stored_D = stored(D)
            rows_G = stored(G, 0)
            total[] = stored_G[] + 10 * stored_F[] + 100 * stored_D[] + 1000 * rows_G[]
            return total
        end

        G: Tensor(Dense(SparseList(Element(false))))
        F: Tensor(SparseByteMap(Element(false)))
        D: Tensor(Dense(Element(0)))
        stored_G: Scalar(0.0)
        stored_F: Scalar(0.0)
        stored_D: Scalar(0.0)
        rows_G: Scalar(0.0)
        total: Scalar(0.0)
        nG1: Scalar(0)
        nG0: Scalar(0)
        """
    )

    calls = [
        body
        for body in executor.compiled.bodies
        if isinstance(body, asm.Construct) and body.kernel != asm.ALLOCATE
    ]
    # The sizes of G are read by glam_size, and the stored counts by
    # glam_dimension_size, none of them in a kernel.
    assert {call.kernel for call in calls} == {"glam_size", "glam_dimension_size"}
    total = 5 / 3 + 10 * 4 + 100 * 3 + 1000 * 3
    assert _from_julia(executor({"G": [_csr(NON_SQUARE != 0)]})) == pytest.approx(total)


@pytest.mark.parametrize(
    "call, formats",
    [
        # stored writes an integer scalar with fill 0.
        ("c = stored(G)", "c: Scalar(0)"),
        # transpose takes a Dense(SparseList) matrix.
        ("G_T = transpose(D)", ""),
        # transpose keeps the format of the matrix.
        ("G_T = transpose(G)", "G_T: Tensor(Dense(SparseList(Element(1.0))))"),
        # stored counts one of the levels of its tensor.
        ("c = stored(G, 2)", "c: Scalar(0.0)"),
        # transpose takes a matrix, not a scalar.
        ("n = size(G, 0)\n            G_T = transpose(n)", ""),
        # diagonal takes a scalar, not a matrix.
        ("I = diagonal(G)", "I: Tensor(Dense(SparseList(Element(false))))"),
        # diagonal writes a Dense(SparseList) matrix of Bool with fill false.
        ("n = size(G, 0)\n            I = diagonal(n)", "I: Tensor(Dense(SparseList(Element(0.0))))"),
        ("n = size(G, 0)\n            I = diagonal(n)", "I: Tensor(Dense(Dense(Element(false))))"),
        # outdegree takes a matrix, not a scalar.
        ("n = size(G, 0)\n            d = outdegree(n)", "d: Tensor(Dense(Element(0.0)))"),
        # outdegree writes a Dense vector of Float64 with fill 0.0.
        ("d = outdegree(G)", "d: Tensor(Dense(Element(0)))"),
    ],
)
def test_executor_rejects_custom_constructors_of_other_formats(call, formats):
    out = call.split("\n")[-1].split(" = ")[0].strip()
    program = f"""
        function f(G, D)
            {call}
            return {out}
        end

        G: Tensor(Dense(SparseList(Element(0.0))))
        D: Tensor(Dense(Dense(Element(0.0))))
        {formats or "G_T: Tensor(Dense(SparseList(Element(0.0))))"}
        """

    with pytest.raises(ValueError, match="must|takes"):
        GlamExecutor(program=program)



def test_julia_module_leaves_returned_storage_to_the_gc():
    executor = GlamExecutor(
        program=
        """
        function f(A)
            nA0 = size(A, 0)
            B = Tensor(nA0)
            B[i] = A[i] + 1.0
            return B
        end

        A: Tensor(Dense(Element(0.0)))
        B: Tensor(Dense(Element(0.0)))
        nA0: Scalar(0)
        """
    )
    module = jl.seval(executor.julia_module.module_name)
    pool = module.GLAM_POOL_1

    first = executor({"A": [finch.asarray(np.array([1.0, 2.0]))]})
    assert finch.to_numpy(first).tolist() == [2.0, 3.0]

    del first
    assert len(pool) == 0
    second = executor({"A": [finch.asarray(np.array([5.0, 6.0]))]})
    assert finch.to_numpy(second).tolist() == [6.0, 7.0]


@pytest.mark.parametrize(
    "optimize, expected",
    (
        ("", frozenset()),
        ("active-set", frozenset({ACTIVE_SET})),
        ("push-pull,", frozenset({PUSH_PULL})),
        (" push-pull , active-set ", frozenset({ACTIVE_SET, PUSH_PULL})),
        ("all", frozenset({ACTIVE_SET, PUSH_PULL, DELTA_STEP})),
        (
            "all,active-set",
            frozenset({ACTIVE_SET, PUSH_PULL, DELTA_STEP}),
        ),
    ),
)
def test_optimize_strings_name_optimizations(optimize, expected):
    assert parse_optimizations(optimize) == expected


def test_unknown_optimizations_are_rejected():
    with pytest.raises(ValueError, match="fusion"):
        parse_optimizations("active-set,fusion")



BATCHED_BELLMAN_FORD = """
    function bellman_ford(W, D0, max_iter)
        nW0 = size(W, 0)
        nW1 = size(W, 1)
        nW2 = size(W, 2)
        nD00 = size(D0, 0)
        nD01 = size(D0, 1)
        G = Tensor(nW0, nW1, nW2)
        G[b, i, j] = W[b, i, j]
        D = Tensor(nD00, nD01)
        D[b, i] = D0[b, i]
        t[] = 0
        while (t[] < max_iter[])
            D[b, j] min= D[b, i] + G[b, i, j]
            t[] = t[] + 1
        end
        return D
    end

    W: Tensor(Dense(Dense(Dense(Element(Inf)))))
    G: Tensor(Dense(Dense(SparseList(Element(Inf)))))
    D0: Tensor(Dense(Dense(Element(Inf))))
    D: Tensor(Dense(Dense(Element(Inf))))
    max_iter: Scalar(0)
    t: Scalar(0)
    nW0: Scalar(0)
    nW1: Scalar(0)
    nW2: Scalar(0)
    nD00: Scalar(0)
    nD01: Scalar(0)
    """


@pytest.mark.parametrize("optimize", ("", "all"))
def test_executor_runs_bellman_ford_on_a_batch_of_graphs(optimize):
    rng = np.random.default_rng(0)
    weights = np.where(rng.random((3, 6, 6)) < 0.3, rng.random((3, 6, 6)), INF)
    # The reduction overwrites D, so each vertex keeps its distance through
    # a zero weight edge to itself.
    weights[:, np.arange(6), np.arange(6)] = 0.0
    initial = np.full((3, 6), INF)
    initial[:, 0] = 0.0
    executor = GlamExecutor(
        BATCHED_BELLMAN_FORD, optimize=optimize
    )
    result = executor(
        {
            "W": [fiber_ftype(("Dense",) * 3, INF).from_numpy(weights)],
            "D0": [fiber_ftype(("Dense",) * 2, INF).from_numpy(initial)],
            "max_iter": [scalar(6)],
        }
    )
    expected = initial.copy()
    for _ in range(6):
        expected = (expected[:, :, None] + weights).min(axis=1)
    np.testing.assert_array_equal(_from_julia(result), expected)


XORSHIFT64 = """
    function f(x, n)
        nx0 = size(x, 0)
        y = Tensor(nx0)
        y[i] = x[i]
        t[] = 0
        while (t[] < n[])
            y[i] = xorshift64(y[i])
            t[] = t[] + 1
        end
        return y
    end

    x: Tensor(Dense(Element(0)))
    n: Scalar(0)
    y: Tensor(Dense(Element(0)))
    t: Scalar(0)
    nx0: Scalar(0)
    """


def _xorshift64(states, n):
    """The states n steps on, as LAGraph_Random_Next advances them."""
    u = states.view(np.uint64).copy()
    for _ in range(n):
        u ^= u << np.uint64(13)
        u ^= u >> np.uint64(7)
        u ^= u << np.uint64(17)
    return u.view(np.int64)


@pytest.mark.parametrize("n", (0, 1, 5))
def test_executor_runs_xorshift64(n):
    # Negative states have their top bit set, which >> shifts out unsigned.
    x = np.array([1, 42, -5, 2**62 + 12345, -(2**63), 0], dtype=np.int64)
    executor = GlamExecutor(XORSHIFT64)

    result = executor({"x": [finch.asarray(x)], "n": [scalar(n)]})
    got = _from_julia(result)
    assert np.array_equal(np.asarray(got, dtype=np.int64), _xorshift64(x, n))


SEED_AND_SCORE = """
    function f(x, d)
        nx0 = size(x, 0)
        s = Tensor(nx0)
        score = Tensor(nx0)
        s[i] = splitmix64(x[i] + 1)
        score[i] = udiv(s[i], d[i])
        return s, score
    end

    x: Tensor(Dense(Element(0)))
    d: Tensor(Dense(Element(0.0)))
    s: Tensor(Dense(Element(0)))
    score: Tensor(Dense(Element(0.0)))
    nx0: Scalar(0)
    """


def _splitmix64(states):
    """splitmix64 of each state, as LAGraph_Random_Seed seeds its states."""
    z = states.view(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def test_executor_seeds_and_scores_unsigned_states():
    x = np.arange(-3, 5, dtype=np.int64)
    d = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    executor = GlamExecutor(SEED_AND_SCORE)

    s, score = executor({"x": [finch.asarray(x)], "d": [finch.asarray(d)]})
    read = _from_julia
    expected = _splitmix64(x + 1)
    assert np.array_equal(np.asarray(read(s), dtype=np.int64).view(np.uint64), expected)
    # Half the states have their top bit set, so they would score negative as Int64.
    assert np.array_equal(np.asarray(read(score)), expected.astype(np.float64) / d)


def _julia_executor(program, path, **kwargs):
    """An executor of the module program is dumped to at path."""
    path = GlamExecutor(program, **kwargs).dump_kernels(path)
    return GlamExecutor.from_julia_file(path)


@pytest.mark.parametrize("optimize", ("", "all"))
def test_julia_executor_runs_a_dumped_module(optimize, tmp_path):
    compiled = GlamExecutor(BELLMAN_FORD, optimize=optimize)
    path = tmp_path / "bellman_ford.jl"
    executor = GlamExecutor.from_julia_file(compiled.dump_kernels(path))
    for source, expected in ((0, [0.0, 1.0, 3.0]), (1, [INF, 0.0, 2.0])):
        args = {"G": [_graph()], "source": [scalar(source)], "max_iter": [scalar(3)]}
        result = executor(args)
        assert result.ftype == compiled(args).ftype
        assert finch.to_numpy(result).tolist() == expected


def test_julia_executor_returns_scalars(tmp_path):
    executor = _julia_executor(
        """
        function f(A, B)
            C[] = A[] + B[]
            return C
        end

        A: Scalar(0)
        B: Scalar(0)
        C: Scalar(0)
        """,
        tmp_path / "f.jl",
    )
    assert executor({"A": [scalar(1)], "B": [scalar(2)]}).item() == 3
    assert executor({"A": [scalar(3)], "B": [scalar(4)]}).item() == 7


def test_julia_executor_rejects_other_arguments(tmp_path):
    executor = _julia_executor(BELLMAN_FORD, tmp_path / "bellman_ford.jl")
    with pytest.raises(TypeError, match="expects a dict of the arguments"):
        executor({"G": [_graph()], "source": [scalar(0)]})
