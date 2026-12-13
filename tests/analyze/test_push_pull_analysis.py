import pytest
from finch.algebra import ffuncs

from glam.algorithms.bfs import bfs_prgm
from glam.executor import NORMALIZATION_PIPELINE
from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import (
    Access,
    Alias,
    PointwiseCall,
    Einsum,
    FixpointLoop,
    Index,
    Literal,
    While,
)
from glam.passes.core_analyze.loop_analysis import LoopAnalysisPass
from glam.passes.core_analyze.loop_dependence_analysis import (
    LoopDependenceAnalysisPass,
)
from glam.passes.core_normalize.lower_fixpoint_loops import LowerFixpointLoops
from glam.passes.core_optimize.insert_push_pull_traversal import (
    find_push_pull,
    valid_orders,
)
from glam.passes.passes import GlamPassContext, run_pipeline

i, j, k, l = Index("i"), Index("j"), Index("k"), Index("l")
B, G, H, L, T = Alias("B"), Alias("G"), Alias("H"), Alias("L"), Alias("T")
VECTOR = "Tensor(Dense(Element(0.0)))"
MATRIX = "Tensor(Dense(SparseList(Element(0.0))))"


def _analyzed(source: str):
    """The normalized function of source and its push-pull analysis."""
    function, formats = GlamParser().parse_glam(source)
    context = GlamPassContext(function, formats)
    passes = (
        *NORMALIZATION_PIPELINE,
        LowerFixpointLoops(),
        LoopAnalysisPass(),
        LoopDependenceAnalysisPass(),
    )
    function = run_pipeline(passes, function, context)
    return function, find_push_pull(context)


def _loop(function):
    return next(
        body
        for body in function.body.bodies
        if isinstance(body, (While, FixpointLoop))
    )


def _statements(function):
    """The statements of function, and those of its loops."""
    for body in function.body.bodies:
        yield body
        if isinstance(body, While):
            yield from body.bodies


def _in_loop(statement: str, L: str = MATRIX, G: str = MATRIX) -> str:
    """statement in a loop which redefines the vector B and the matrix L,
    where G and H are invariant matrices and X an invariant vector."""
    return f"""
    function f(G, H, L, X, n)
        nG0 = size(G, 0)
        B = Tensor(nG0)
        Y = Tensor(nG0)
        t[] = 0
        while (t[] < n[])
            {statement}
            B[i] = B[i] + 1.0
            L[i, j] = L[i, j] * 2.0
            t[] = t[] + 1
        end
        return Y
    end

    G: {G}
    H: {MATRIX}
    L: {L}
    B: {VECTOR}
    X: {VECTOR}
    Y: {VECTOR}
    n: Scalar(0)
    t: Scalar(0)
    nG0: Scalar(0)
    """


def _orders(source: str):
    """The loop orders of the statements of source which write Y."""
    function, info = _analyzed(source)
    return [
        info.get_orders(body)
        for body in _statements(function)
        if isinstance(body, Einsum) and body.tns.name in ("Y", "#Y#0")
    ]


def test_bfs_frontier_update_runs_in_either_order():
    function, info = _analyzed(bfs_prgm)
    (orders,) = [
        info.get_orders(body)
        for body in _loop(function).bodies
        if info.get_orders(body) is not None
    ]
    assert orders == ((Access(G, (i, j)),), ((i, j), (j, i)))


BFS_WITH_VISITED = """
function bfs(G, source)
    nG0 = size(G, 0)
    frontier = Tensor(nG0)
    visited = Tensor(nG0)

    frontier[source[]] = true
    nonempty[] = true
    while (nonempty[])
        visited[i] = visited[i] or frontier[i]
        frontier[j] or= frontier[i] and G[i, j] and not visited[j]
        nonempty[] or= frontier[i]
    end
    return visited
end

G: Tensor(Dense(SparseList(Element(false))))
frontier: Tensor(SparseByteMap(Element(false)))
visited: Tensor(Dense(Element(false)))
source: Scalar(0)
nonempty: Scalar(false)
nG0: Scalar(0)
"""


def test_bfs_frontier_update_reads_the_complement_of_visited():
    function, info = _analyzed(BFS_WITH_VISITED)
    (statement,) = [
        body for body in _loop(function).bodies if info.get_orders(body) is not None
    ]
    assert info.get_orders(statement) == ((Access(G, (i, j)),), ((i, j), (j, i)))
    # not false is true, the identity of and, so the complement is a union,
    # and the frontier and G, whose fill false annihilates and, intersect.
    assert info.get_ones(statement) == {
        PointwiseCall(Literal(ffuncs.logical_not), (Access(Alias("visited"), (j,)),))
    }


def test_identity_fills_are_a_union():
    # The fills, 0.0, are the identity of +, so + is a union under min=.
    function, info = _analyzed(_in_loop("Y[j] min= B[i] + G[i, j]"))
    (statement,) = [
        body
        for body in _statements(function)
        if isinstance(body, Einsum) and body.tns.name in ("Y", "#Y#0")
    ]
    assert info.get_orders(statement) == ((Access(G, (i, j)),), ((i, j), (j, i)))
    assert info.get_ones(statement) == {Access(B, (i,)), Access(G, (i, j))}


def test_annihilating_fills_intersect():
    function, info = _analyzed(_in_loop("Y[i] += B[i] * G[i, j] * X[j]"))
    (statement,) = [
        body
        for body in _statements(function)
        if isinstance(body, Einsum) and body.tns.name in ("Y", "#Y#0")
    ]
    assert info.get_orders(statement) is not None
    assert info.get_ones(statement) == set()


def test_invariant_matrices_run_in_every_order():
    # Case 2: G and H may each be read in either orientation.
    (orders,) = _orders(_in_loop("Y[i] += B[i] * G[i, j] * H[j, k] * X[k]"))
    assert orders == (
        (Access(G, (i, j)), Access(H, (j, k))),
        ((i, j, k), (i, k, j), (j, i, k), (j, k, i), (k, i, j), (k, j, i)),
    )


def test_loop_dependent_matrix_is_visited_in_storage_order():
    # Case 3: L is visited in storage order, so j comes before k.
    (orders,) = _orders(_in_loop("Y[i] += B[i] * G[i, j] * L[j, k] * X[k]"))
    assert orders == ((Access(G, (i, j)),), ((i, j, k), (j, i, k), (j, k, i)))


def test_invariant_matrices_beside_a_loop_dependent_one_stay_free():
    # L fixes j before k, and G and H may be read in either orientation.
    (orders,) = _orders(_in_loop("Y[i] += G[i, j] * L[j, k] * H[i, k]"))
    assert orders == (
        (Access(G, (i, j)), Access(H, (i, k))),
        ((i, j, k), (j, i, k), (j, k, i)),
    )


@pytest.mark.parametrize(
    "statement, formats",
    [
        # Not a reduction.
        ("Y[i] = B[i] * 2.0", {}),
        # Only loop dependent matrices.
        ("Y[i] += B[i] * L[i, j]", {}),
        # Only vectors are loop invariant.
        ("Y[i] += B[i] * X[i]", {}),
        # + under += is not a semiring.
        ("Y[j] += B[i] + G[i, j]", {}),
        # G's fill, 5.0, is neither 1_S of +, 0.0, nor 0_S, Inf, the
        # identity of min=.
        ("Y[j] min= B[i] + G[i, j]", {"G": "Tensor(Dense(SparseList(Element(5.0))))"}),
        # The hoisted 2.0 + B[i] holds 2.0, neither 1.0 nor 0.0.
        ("Y[i] += (2.0 + B[i]) * G[i, j]", {}),
        # The loop dependent L fixes i before j, the only order G may take.
        ("Y[i] += G[i, j] * L[i, j] * B[j]", {}),
    ],
)
def test_other_statements_are_not_candidates(statement, formats):
    assert _orders(_in_loop(statement, **formats)) == [None]


def test_statements_outside_of_loops_are_not_candidates():
    source = _in_loop("t[] = t[]").replace(
        "        while", "        Y[j] += X[i] * G[i, j]\n        while"
    )
    assert _orders(source) == [None]


def test_valid_orders_visit_each_fixed_tensor_in_storage_order():
    assert valid_orders((i, j, k), ((j, k), (k, i))) == ((j, k, i),)
    assert valid_orders((i, j), ()) == ((i, j), (j, i))
    assert valid_orders((i, j, k, l), ((i, j, k),)) == (
        (i, j, k, l),
        (i, j, l, k),
        (i, l, j, k),
        (l, i, j, k),
    )


def test_written_tensor_is_visited_in_storage_order():
    source = f"""
    function f(G, H, X, n)
        nG0 = size(G, 0)
        nH1 = size(H, 1)
        nX0 = size(X, 0)
        Y = Tensor(nG0, nH1, nX0)
        t[] = 0
        while (t[] < n[])
            Y[i, j, k] += G[i, l] * H[l, j] * X[k]
            t[] = t[] + 1
        end
        return Y
    end

    G: {MATRIX}
    H: {MATRIX}
    X: {VECTOR}
    Y: Tensor(Dense(Dense(Dense(Element(0.0)))))
    n: Scalar(0)
    t: Scalar(0)
    nG0: Scalar(0)
    nH1: Scalar(0)
    nX0: Scalar(0)
    """
    function, info = _analyzed(source)
    (statement,) = [
        body
        for body in _loop(function).bodies
        if isinstance(body, Einsum) and body.idxs == (i, j, k)
    ]
    # Y is written in storage order, so i, j and k come in that order.
    assert info.get_orders(statement) == (
        (Access(G, (i, l)), Access(H, (l, j))),
        ((i, l, j, k), (i, j, l, k), (i, j, k, l), (l, i, j, k)),
    )


def _tensor_program(statement: str, loop_dependent: str = "") -> str:
    """statement in a loop of n iterations over the 3-D tensor T, the matrix
    G and the vector X."""
    return f"""
    function f(T, G, X, n)
        nT0 = size(T, 0)
        B = Tensor(nT0)
        Y = Tensor(nT0)
        t[] = 0
        while (t[] < n[])
            {statement}
            B[i] = Y[i] + 1.0
            {loop_dependent}
            t[] = t[] + 1
        end
        return B
    end

    T: Tensor(Dense(Dense(SparseList(Element(0.0)))))
    G: {MATRIX}
    B: {VECTOR}
    X: {VECTOR}
    Y: {VECTOR}
    n: Scalar(0)
    t: Scalar(0)
    nT0: Scalar(0)
    """


def test_invariant_3d_tensor_runs_in_every_order():
    (orders,) = _orders(_tensor_program("Y[i] += B[i] * T[i, j, k] * X[k]"))
    assert orders == (
        (Access(T, (i, j, k)),),
        ((i, j, k), (i, k, j), (j, i, k), (j, k, i), (k, i, j), (k, j, i)),
    )


def test_loop_dependent_3d_tensor_is_visited_in_storage_order():
    source = _tensor_program(
        "Y[i] += T[i, j, k] * G[k, l] * X[l]", "T[i, j, k] = T[i, j, k] * 2.0"
    )
    (orders,) = _orders(source)
    assert orders == (
        (Access(G, (k, l)),),
        ((i, j, k, l), (i, j, l, k), (i, l, j, k), (l, i, j, k)),
    )
