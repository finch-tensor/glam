import finch
import numpy as np
import pytest
import scipy.sparse as sp
from finch.compile_jl.interop import tensor_to_jl
from finch.compile_jl.julia import jl

from glam.algorithms import bfs_prgm
from glam.executor import GlamExecutor, GlamJuliaExecutor
from glam.ir import core_nodes as glm
from glam.ir.formats import scalar
from glam.passes.utils import nested_statements


@pytest.fixture(params=[True, False], ids=["interpreter", "julia_module"])
def use_interpreter(request):
    return request.param


NON_SQUARE = np.array(
    [[0.0, 1.0, 0.0, 2.0], [3.0, 0.0, 0.0, 0.0], [0.0, 0.0, 4.0, 5.0]]
)

TRANSPOSE = """
function f(G)
    G_T = transpose(G)
    return G_T
end

G: Tensor(Dense(SparseList(Element(0.0))))
G_T: Tensor(Dense(SparseList(Element(0.0))))
"""

# Reads the transpose of G and releases it, then allocates a tensor of its
# format, which the released transpose's storage would be reused for.
TRANSPOSE_THEN_ALLOCATE = """
function f(G)
    G_T = transpose(G)
    R = Tensor(size(G, 1))
    R[i] += G_T[i, j]
    H = Tensor(size(G, 0), size(G, 1))
    H[i, j] = G[i, j] * 2.0
    S[] += H[i, j]
    T[] += R[i]
    U[] = S[] + T[]
    return U
end

G: Tensor(Dense(SparseList(Element(0.0))))
G_T: Tensor(Dense(SparseList(Element(0.0))))
H: Tensor(Dense(SparseList(Element(0.0))))
R: Tensor(Dense(Element(0.0)))
S: Scalar(0.0)
T: Scalar(0.0)
U: Scalar(0.0)
"""


def _csr(dense):
    """A Dense(SparseList) tensor of the rows of dense."""
    mat = sp.csr_matrix(dense)
    mat.indices = mat.indices.astype(np.int64)
    mat.indptr = mat.indptr.astype(np.int64)
    return finch.FiberTensor.from_scipy_csr(mat)


def _dense(tns):
    """tns as a numpy array, read through Julia, which converts sparse
    tensors that finch.to_numpy does not."""
    raw = getattr(tns, "raw_julia_obj", None)
    if raw is None:
        raw = tensor_to_jl(tns)
    # Julia orders the dimensions of the tensor in reverse.
    return np.asarray(jl.Array(raw)).T


def test_transpose_of_a_matrix_with_a_given_transpose_returns_it(use_interpreter):
    executor = GlamExecutor(TRANSPOSE, use_interpreter=use_interpreter)
    # A stand-in for the transpose, so a computed one would differ from it.
    given = _csr(np.ones((4, 3)))
    result = executor({"G": [_csr(NON_SQUARE), (given, (1, 0))]})
    np.testing.assert_array_equal(_dense(result), np.ones((4, 3)))


def test_transpose_without_a_given_transpose_is_computed(use_interpreter):
    executor = GlamExecutor(TRANSPOSE, use_interpreter=use_interpreter)
    result = executor({"G": [_csr(NON_SQUARE)]})
    np.testing.assert_array_equal(_dense(result), NON_SQUARE.T)


def test_given_transpose_is_not_released_for_reuse(use_interpreter):
    executor = GlamExecutor(TRANSPOSE_THEN_ALLOCATE, use_interpreter=use_interpreter)
    given = _csr(NON_SQUARE.T)
    expected = 2 * NON_SQUARE.sum() + NON_SQUARE.sum()
    for _ in range(3):
        result = executor({"G": [_csr(NON_SQUARE), (given, (1, 0))]})
        assert result.item() == pytest.approx(expected)
    np.testing.assert_array_equal(_dense(given), NON_SQUARE.T)


@pytest.mark.parametrize("optimize", ("", "all"))
def test_bfs_with_a_given_transpose_matches_without(use_interpreter, optimize):
    rng = np.random.default_rng(0)
    mat = sp.random(40, 40, density=0.08, random_state=rng, format="csr")
    mat = (mat + mat.T).astype(bool).tocsr()
    executor = GlamExecutor(bfs_prgm, optimize=optimize, use_interpreter=use_interpreter)
    without = executor({"G": [_csr(mat)], "source": [scalar(0)]})
    given = executor({"G": [_csr(mat), (_csr(mat.T), (1, 0))], "source": [scalar(0)]})
    np.testing.assert_array_equal(_dense(without), _dense(given))


def _symmetric_graph():
    rng = np.random.default_rng(0)
    mat = sp.random(40, 40, density=0.08, random_state=rng, format="csr")
    return (mat + mat.T).astype(bool).tocsr()


def _transposes(executor):
    """The names of the transposes and transpose lookups of the core program
    of executor."""
    return [
        statement.name.val
        for statement in nested_statements(executor.core_program.body.bodies)
        if isinstance(statement, glm.CustomConstructor)
        and statement.name.val in ("transpose", "has_transpose")
    ]


def test_bfs_with_a_declared_transpose_matches_without(use_interpreter):
    mat = _symmetric_graph()
    without = GlamExecutor(bfs_prgm, use_interpreter=use_interpreter)(
        {"G": [_csr(mat)], "source": [scalar(0)]}
    )
    executor = GlamExecutor(
        bfs_prgm,
        optimize="push-pull",
        use_interpreter=use_interpreter,
        metadata={"push_pull_transposes": ["G"]},
    )
    given = executor({"G": [_csr(mat), (_csr(mat.T), (1, 0))], "source": [scalar(0)]})
    np.testing.assert_array_equal(_dense(without), _dense(given))


def test_bfs_with_a_graph_given_as_its_own_transpose_matches_without(use_interpreter):
    mat = _symmetric_graph()
    without = GlamExecutor(bfs_prgm, use_interpreter=use_interpreter)(
        {"G": [_csr(mat)], "source": [scalar(0)]}
    )
    executor = GlamExecutor(
        bfs_prgm,
        optimize="push-pull",
        use_interpreter=use_interpreter,
        metadata={"push_pull_transposes": ["G"]},
    )
    # A symmetric graph is its own transpose, so the same tensor is given.
    G = _csr(mat)
    given = executor({"G": [G, (G, (1, 0))], "source": [scalar(0)]})
    np.testing.assert_array_equal(_dense(without), _dense(given))
    np.testing.assert_array_equal(_dense(G), mat.toarray())


def test_declared_transpose_is_only_looked_up():
    executor = GlamExecutor(
        bfs_prgm, optimize="push-pull", metadata={"push_pull_transposes": ["G"]}
    )
    assert _transposes(executor) == ["transpose"]
    assert executor.required_transposes == [(glm.Alias("G"), (1, 0))]


def test_undeclared_transpose_is_computed_when_not_given():
    executor = GlamExecutor(bfs_prgm, optimize="push-pull")
    assert _transposes(executor) == ["has_transpose", "transpose"]
    assert executor.required_transposes == []


def test_declared_transpose_must_be_given():
    executor = GlamExecutor(
        bfs_prgm, optimize="push-pull", metadata={"push_pull_transposes": ["G"]}
    )
    with pytest.raises(TypeError, match="must be given its transpose"):
        executor({"G": [_csr(_symmetric_graph())], "source": [scalar(0)]})


def test_push_pull_reads_only_declared_tensors_through_transposes():
    # source is the only other argument, so G is read in storage order.
    executor = GlamExecutor(
        bfs_prgm, optimize="push-pull", metadata={"push_pull_transposes": []}
    )
    assert _transposes(executor) == []


@pytest.mark.parametrize("names", (["source"], ["H"], "G", [0]))
def test_executor_rejects_declared_transposes_of_non_matrix_arguments(names):
    with pytest.raises(ValueError, match="push_pull_transposes"):
        GlamExecutor(
            bfs_prgm, optimize="push-pull", metadata={"push_pull_transposes": names}
        )


@pytest.mark.parametrize(
    "args, match",
    [
        # Not a dict.
        ([_csr(NON_SQUARE)], "dict of the arguments"),
        # A missing argument.
        ({}, "dict of the arguments"),
        # An extra argument.
        ({"G": [_csr(NON_SQUARE)], "H": [_csr(NON_SQUARE)]}, "dict of the arguments"),
        # Not a list.
        ({"G": _csr(NON_SQUARE)}, "non-empty list"),
        # An empty list.
        ({"G": []}, "non-empty list"),
        # A transpose without its perm.
        ({"G": [_csr(NON_SQUARE), _csr(NON_SQUARE.T)]}, "pairs"),
        # A transpose by the identity.
        ({"G": [_csr(NON_SQUARE), (_csr(NON_SQUARE), (0, 1))]}, "not a permutation"),
        # A transpose by a perm of the wrong length.
        ({"G": [_csr(NON_SQUARE), (_csr(NON_SQUARE.T), (1, 0, 2))]}, "not a permutation"),
        # A transpose of the wrong shape.
        ({"G": [_csr(NON_SQUARE), (_csr(NON_SQUARE), (1, 0))]}, "must have shape"),
        # A transpose of the wrong format.
        (
            {"G": [_csr(NON_SQUARE), (finch.asarray(NON_SQUARE.T), (1, 0))]},
            "must have format",
        ),
        # The same transpose twice.
        (
            {"G": [_csr(NON_SQUARE), *[(_csr(NON_SQUARE.T), (1, 0))] * 2]},
            "twice",
        ),
    ],
)
def test_executor_rejects_malformed_arguments(args, match):
    executor = GlamExecutor(TRANSPOSE)
    with pytest.raises(TypeError, match=match):
        executor(args)


def test_executor_rejects_a_transpose_for_a_vector():
    executor = GlamExecutor(
        """
        function f(v)
            return v
        end

        v: Tensor(Dense(Element(0.0)))
        """
    )
    v = finch.asarray(np.zeros(3))
    with pytest.raises(TypeError, match="not a permutation"):
        executor({"v": [v, (v, (0,))]})


CUBE = np.arange(24, dtype=np.float64).reshape(2, 3, 4) * (np.arange(4) % 3 != 0)

# Transposes a sparse copy of X by its axes.
TRANSPOSE_SPARSE_CUBE = """
function f(X)
    S = Tensor(size(X, 0), size(X, 1), size(X, 2))
    S[a, b, c] = X[a, b, c]
    P = transpose(S, 2, 0, 1)
    return P
end

X: Tensor(Dense(Dense(Dense(Element(0.0)))))
S: Tensor(Dense(Dense(SparseList(Element(0.0)))))
P: Tensor(Dense(Dense(SparseList(Element(0.0)))))
"""

# Transposes X by its axes twice, and the result of the first back.
TRANSPOSE_CUBE = """
function f(X)
    P = transpose(X, 2, 0, 1)
    Q = transpose(X, 1, 0, 2)
    B = transpose(P, 1, 2, 0)
    return P, Q, B
end

X: Tensor(Dense(Dense(Dense(Element(0.0)))))
P: Tensor(Dense(Dense(Dense(Element(0.0)))))
Q: Tensor(Dense(Dense(Dense(Element(0.0)))))
B: Tensor(Dense(Dense(Dense(Element(0.0)))))
"""


def test_sparse_transpose_by_axes_is_computed(use_interpreter):
    executor = GlamExecutor(TRANSPOSE_SPARSE_CUBE, use_interpreter=use_interpreter)
    result = executor({"X": [finch.asarray(CUBE)]})
    np.testing.assert_array_equal(_dense(result), np.transpose(CUBE, (2, 0, 1)))


def test_transposes_by_axes_without_given_ones_are_computed(use_interpreter):
    executor = GlamExecutor(TRANSPOSE_CUBE, use_interpreter=use_interpreter)
    P, Q, B = executor({"X": [finch.asarray(CUBE)]})
    np.testing.assert_array_equal(_dense(P), np.transpose(CUBE, (2, 0, 1)))
    np.testing.assert_array_equal(_dense(Q), np.transpose(CUBE, (1, 0, 2)))
    np.testing.assert_array_equal(_dense(B), CUBE)


def test_given_transposes_by_axes_are_returned(use_interpreter):
    executor = GlamExecutor(TRANSPOSE_CUBE, use_interpreter=use_interpreter)
    # Stand-ins for the transposes, so computed ones would differ from them.
    given_P = finch.asarray(np.full((4, 2, 3), 7.0))
    given_Q = finch.asarray(np.full((3, 2, 4), 8.0))
    P, Q, B = executor(
        {"X": [finch.asarray(CUBE), (given_P, (2, 0, 1)), (given_Q, (1, 0, 2))]}
    )
    np.testing.assert_array_equal(_dense(P), np.full((4, 2, 3), 7.0))
    np.testing.assert_array_equal(_dense(Q), np.full((3, 2, 4), 8.0))
    # The transpose of the given P back to the axes of X is X itself.
    np.testing.assert_array_equal(_dense(B), CUBE)


def test_given_transpose_by_some_axes_leaves_others_computed(use_interpreter):
    executor = GlamExecutor(TRANSPOSE_CUBE, use_interpreter=use_interpreter)
    given_Q = finch.asarray(np.full((3, 2, 4), 8.0))
    P, Q, _ = executor({"X": [finch.asarray(CUBE), (given_Q, (1, 0, 2))]})
    np.testing.assert_array_equal(_dense(P), np.transpose(CUBE, (2, 0, 1)))
    np.testing.assert_array_equal(_dense(Q), np.full((3, 2, 4), 8.0))


def test_julia_executor_runs_bfs_with_a_provided_transpose(tmp_path):
    mat = _symmetric_graph()
    executor = GlamExecutor(
        bfs_prgm,
        optimize="push-pull",
        use_interpreter=False,
        metadata={"push_pull_transposes": ["G"]},
    )
    julia_executor = GlamJuliaExecutor(executor.dump_kernels(tmp_path / "bfs.jl"))
    args = {"G": [_csr(mat), (_csr(mat.T), (1, 0))], "source": [scalar(0)]}
    np.testing.assert_array_equal(
        _dense(executor(args)), _dense(julia_executor(args))
    )
