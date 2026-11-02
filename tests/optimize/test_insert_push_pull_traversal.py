import finch
import numpy as np
import pytest
import scipy.sparse as sp
from finch.algebra import ffuncs
from finch.compile import size
from scipy.sparse.csgraph import shortest_path

from glam.algorithms.bfs import bfs_prgm
from glam.executor import NORMALIZATION_PIPELINE, GlamExecutor
from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import (
    Access,
    Alias,
    Allocation,
    Call,
    CustomConstructor,
    Einsum,
    FixpointLoop,
    IfElse,
    Index,
    Literal,
    While,
)
from glam.ir.formats import scalar
from glam.passes.core_analyze.loop_analysis import LoopAnalysisPass
from glam.passes.core_analyze.loop_dependence_analysis import LoopDependenceAnalysisPass
from glam.passes.core_analyze.push_pull_analysis import PushPullAnalysisPass
from glam.passes.core_optimize.insert_push_pull_traversal import (
    DEGREE_SUM_FORMAT,
    InsertPushPullTraversal,
    free_levels,
    einsum_variant_for_order,
    transpose,
)
from glam.passes.core_optimize.loop_ordering import LOOP_ORDER
from glam.passes.passes import GlamPassContext, run_pipeline
from glam.passes.utils import expression_accesses

# BFS with a dense frontier, so visited is not counted.
DENSE_BFS = """
function bfs(G, source)
    visited = Tensor(size(G, 0))
    frontier = Tensor(size(G, 0))
    frontier[source[]] = true
    level = Tensor(size(G, 0))
    level_idx[] = 1
    fnz_count[] = 1
    while fnz_count[] > 0
        level[i] = level[i] | (frontier[i] * level_idx[])
        visited[i] = visited[i] or frontier[i]
        frontier[j] or= frontier[i] and G[i, j] and not visited[j]
        fnz_count[] += frontier[i]
        level_idx[] = level_idx[] + 1
    end
    return level
end

G: Tensor(Dense(SparseList(Element(false))))
visited: Tensor(Dense(Element(false)))
frontier: Tensor(Dense(Element(false)))
level: Tensor(Dense(Element(0)))
source: Scalar(0)
level_idx: Scalar(0)
fnz_count: Scalar(0)
"""

i, j, k = Index("i"), Index("j"), Index("k")
G, H, frontier, visited = Alias("G"), Alias("H"), Alias("frontier"), Alias("visited")
VECTOR = "Tensor(Dense(Element(0.0)))"
MATRIX = "Tensor(Dense(SparseList(Element(0.0))))"


def _rewritten(source: str):
    """The function of source after InsertPushPullTraversal, and its context."""
    function, formats = GlamParser().parse_glam(source)
    context = GlamPassContext(function, formats)
    passes = (
        *NORMALIZATION_PIPELINE,
        LoopAnalysisPass(),
        LoopDependenceAnalysisPass(),
        PushPullAnalysisPass(),
        InsertPushPullTraversal(),
    )
    return run_pipeline(passes, function, context), context


def _loop(function):
    return next(
        body
        for body in function.body.bodies
        if isinstance(body, (While, FixpointLoop))
    )


def _defining(bodies, prefix: str):
    """The statements of bodies which define an alias named with prefix."""
    return [
        body
        for body in bodies
        if isinstance(body, (Einsum, CustomConstructor))
        and body.tns.name.startswith(prefix)
    ]


def _leaves(bodies):
    """The variants under the branches of bodies, in order."""
    for body in bodies:
        if isinstance(body, IfElse):
            yield from _leaves(body.if_bodies)
            yield from _leaves(body.else_bodies)
        elif isinstance(body, Einsum) and body.get_metadata(LOOP_ORDER) is not None:
            yield body


def _matrix_program(statement: str, loop_dependent: str = "") -> str:
    """statement in a loop of n iterations which then sets B to Y + 1, where G
    and H are invariant matrices and X an invariant vector."""
    return f"""
    function f(G, H, L, X, n)
        B = Tensor(size(G, 0))
        Y = Tensor(size(G, 0))
        t[] = 0
        while t[] < n[]
            {statement}
            B[i] = Y[i] + 1.0
            {loop_dependent}
            t[] = t[] + 1
        end
        return B
    end

    G: {MATRIX}
    H: {MATRIX}
    L: Tensor(Dense(Dense(Element(0.0))))
    B: {VECTOR}
    X: {VECTOR}
    Y: {VECTOR}
    n: Scalar(0)
    t: Scalar(0)
    """


def _sizes(*args):
    return Call(Literal(size), args)


def _min(a, b):
    return Call(Literal(ffuncs.min), (a, b))


def _pull_cost(bodies):
    """Pulling visits each j, the fewer of the rows of the transpose of G and
    the extent of visited, and reduces i for free."""
    (g_t,) = _defining(bodies, "#G_T")
    return _min(_sizes(g_t.tns, Literal(0)), _sizes(visited, Literal(0)))


def test_bfs_costs_the_rows_of_g_by_the_out_degrees_of_the_frontier():
    function, context = _rewritten(bfs_prgm)
    bodies = _loop(function).bodies
    (frontier_stored,) = _defining(bodies, "#frontier_stored")
    assert frontier_stored == CustomConstructor(
        frontier_stored.tns, Literal("stored"), (frontier,)
    )
    (degree,) = _defining(bodies, "#G_degree")
    assert degree == CustomConstructor(degree.tns, Literal("out_degree"), (G,))
    # The out degrees of the rows of G the frontier visits, as a float.
    (degree_sum,) = _defining(bodies, "#push_pull_degree_sum")
    assert context.formats[degree_sum.tns] == DEGREE_SUM_FORMAT
    assert degree_sum.arg == Call(
        Literal(ffuncs.where),
        (
            Call(Literal(ffuncs.ne), (Access(frontier, (i,)), Literal(False))),
            Access(degree.tns, (i,)),
            Literal(0.0),
        ),
    )
    pull, push = _defining(bodies, "#push_pull_cost")
    assert pull.arg == _pull_cost(bodies)
    # Pushing visits the fewer of the frontier and the rows of G, then the
    # fewer of the out degrees of the frontier per row visited and the
    # vertices.
    level_i = _min(Access(frontier_stored.tns, ()), _sizes(G, Literal(0)))
    per_row = Call(
        Literal(ffuncs.truediv),
        (
            Access(degree_sum.tns, ()),
            Call(Literal(ffuncs.max), (level_i, Literal(1))),
        ),
    )
    assert push.arg == Call(
        Literal(ffuncs.mul),
        (level_i, _min(per_row, _sizes(visited, Literal(0)))),
    )


def test_rows_no_filter_lets_through_cost_every_stored_entry():
    # Nothing filters j, so the sparse k of H costs its stored entries per
    # row in every order which visits j before k.
    function, _ = _rewritten(_matrix_program("Y[i] += B[i] * G[i, j] * H[j, k] * X[k]"))
    bodies = _loop(function).bodies
    (h_stored,) = _defining(bodies, "#H_stored")
    assert h_stored == CustomConstructor(h_stored.tns, Literal("stored"), (H,))
    assert _defining(bodies, "#H_degree") == []


def test_bfs_branches_to_the_cheaper_variant():
    function, _ = _rewritten(bfs_prgm)
    bodies = _loop(function).bodies
    pull, push = _defining(bodies, "#push_pull_cost")
    (condition,) = _defining(bodies, "#push_pull_condition")
    assert condition.arg == Call(
        Literal(ffuncs.le), (Access(pull.tns, ()), Access(push.tns, ()))
    )
    branch = next(body for body in bodies if isinstance(body, IfElse))
    assert branch.cond == Access(condition.tns, ())
    (pulled,) = branch.if_bodies
    (pushed,) = branch.else_bodies
    assert pulled.get_metadata(LOOP_ORDER) == (j, i)
    assert any(a.tns.name.startswith("#G_T") for a in pulled.arg.args[0].args)
    assert pushed.get_metadata(LOOP_ORDER) == (i, j)
    assert Access(G, (i, j)) in pushed.arg.args[0].args


def test_dense_filters_cost_their_extent():
    # The dense frontier costs its extent too, without counting its entries.
    function, _ = _rewritten(DENSE_BFS)
    bodies = _loop(function).bodies
    assert _defining(bodies, "#frontier_stored") == []
    pull, push = _defining(bodies, "#push_pull_cost")
    assert pull.arg == _pull_cost(bodies)
    assert push.arg.args[0] == _min(
        _sizes(frontier, Literal(0)), _sizes(G, Literal(0))
    )


def test_transpose_of_a_dense_sparse_list_matrix_is_a_custom_kernel():
    _, context = _rewritten(bfs_prgm)
    (call,), fresh = transpose(Access(G, (i, j)), context.formats)
    assert fresh.name.startswith("#G_T")
    assert context.formats[fresh] == context.formats[G]
    assert call == CustomConstructor(fresh, Literal("transpose"), (G,))


def test_transpose_of_a_dense_matrix_is_a_copy():
    _, context = _rewritten(DENSE_BFS.replace("Dense(SparseList(", "Dense(Dense("))
    (*sizes, allocation, copy), fresh = transpose(Access(G, (i, j)), context.formats)
    assert [size.arg.args[1] for size in sizes] == [Literal(1), Literal(0)]
    assert allocation == Allocation(fresh, tuple(Access(s.tns, ()) for s in sizes))
    assert copy == Einsum(Literal(ffuncs.overwrite), fresh, (j, i), Access(G, (i, j)))


def test_variant_reads_the_transpose_of_matrices_against_storage_order():
    G_T, H_T = Alias("G_T"), Alias("H_T")
    arg = Call(Literal(ffuncs.mul), (Access(G, (i, j)), Access(H, (j, k))))
    statement = Einsum(Literal(ffuncs.add), Alias("Y"), (i,), arg)
    variant = einsum_variant_for_order(statement, (j, i, k), {G: G_T, H: H_T})
    assert variant.arg.args == (Access(G_T, (j, i)), Access(H, (j, k)))
    assert variant.get_metadata(LOOP_ORDER) == (j, i, k)


@pytest.mark.parametrize(
    "order, writes, free",
    [
        ((j, i), (j,), {i}),
        ((i, j), (j,), set()),
        ((i, k), (), {i, k}),
        ((j, i, k), (i,), {k}),
    ],
)
def test_reductions_after_the_last_write_are_free(order, writes, free):
    assert free_levels(order, writes) == free


def test_invariant_matrices_dispatch_to_every_order():
    # Case 2: all six orders of the three indices are valid.
    function, _ = _rewritten(_matrix_program("Y[i] += B[i] * G[i, j] * H[j, k] * X[k]"))
    bodies = _loop(function).bodies
    assert len(_defining(bodies, "#push_pull_cost")) == 6
    assert len(_defining(bodies, "#push_pull_condition")) == 5
    variants = list(_leaves(bodies))
    orders = [variant.get_metadata(LOOP_ORDER) for variant in variants]
    assert sorted(orders) == sorted(
        [(i, j, k), (i, k, j), (j, i, k), (j, k, i), (k, i, j), (k, j, i)]
    )
    for variant, order in zip(variants, orders):
        (g,) = [a for a in expression_accesses(variant.arg) if set(a.idxs) == {i, j}]
        assert (g.tns == G) == (order.index(i) < order.index(j))


def test_loop_dependent_matrix_is_visited_in_storage_order():
    # Case 3: every order visits j before k, as L is only read that way.
    source = _matrix_program(
        "Y[i] += B[i] * G[i, j] * L[j, k] * X[k]", "L[i, j] = L[i, j] * 0.5"
    )
    function, _ = _rewritten(source)
    variants = list(_leaves(_loop(function).bodies))
    assert [v.get_metadata(LOOP_ORDER) for v in variants] == [
        (i, j, k),
        (j, i, k),
        (j, k, i),
    ]


def _bfs_graph(n: int = 60):
    rng = np.random.default_rng(0)
    mat = sp.random(n, n, density=0.05, random_state=rng, format="csr")
    mat = (mat + mat.T).astype(bool).tocsr()
    mat.sort_indices()
    # The kernels are compiled for Int64 coordinates.
    mat.indices = mat.indices.astype(np.int64)
    mat.indptr = mat.indptr.astype(np.int64)
    return mat


def _csr(mat):
    mat = sp.csr_matrix(mat)
    mat.sort_indices()
    mat.indices = mat.indices.astype(np.int64)
    mat.indptr = mat.indptr.astype(np.int64)
    return finch.FiberTensor.from_scipy_csr(mat)


@pytest.mark.parametrize("use_interpreter", (True, False))
@pytest.mark.parametrize("source", (DENSE_BFS, bfs_prgm))
def test_executor_transposes_once_and_matches_scipy(use_interpreter, source):
    mat = _bfs_graph()
    executor = GlamExecutor(source, optimize="all", use_interpreter=use_interpreter)
    # The transpose is moved out of the loop.
    transposes = [
        body
        for body in executor.core_program.body.bodies
        if isinstance(body, CustomConstructor) and body.tns.name.startswith("#G_T")
    ]
    assert len(transposes) == 1

    result = executor(
        {"G": [finch.FiberTensor.from_scipy_csr(mat)], "source": [scalar(0)]}
    )
    depths = shortest_path(mat, unweighted=True, indices=0)
    expected = np.where(np.isfinite(depths), depths + 1, 0)
    np.testing.assert_array_equal(finch.to_numpy(result), expected)


@pytest.mark.parametrize("use_interpreter", (True, False))
@pytest.mark.parametrize(
    "statement, loop_dependent",
    [
        ("Y[i] += B[i] * G[i, j] * H[j, k] * X[k]", ""),
        ("Y[i] += B[i] * G[i, j] * L[j, k] * X[k]", "L[i, j] = L[i, j] * 0.5"),
    ],
)
def test_executor_matches_numpy_for_matrix_chains(
    use_interpreter, statement, loop_dependent
):
    rng = np.random.default_rng(1)
    n = 12
    g = sp.random(n, n, density=0.3, random_state=rng).toarray()
    h = sp.random(n, n, density=0.3, random_state=rng).toarray()
    l = rng.random((n, n))
    x = rng.random(n)
    executor = GlamExecutor(
        _matrix_program(statement, loop_dependent),
        optimize="all",
        use_interpreter=use_interpreter,
    )
    result = executor(
        {
            "G": [_csr(g)],
            "H": [_csr(h)],
            "L": [finch.asarray(l)],
            "X": [finch.asarray(x)],
            "n": [scalar(3)],
        }
    )

    b = np.zeros(n)
    for _ in range(3):
        middle = h if not loop_dependent else l
        b = b * (g @ (middle @ x)) + 1.0
        if loop_dependent:
            l = l * 0.5
    np.testing.assert_allclose(finch.to_numpy(result), b)
