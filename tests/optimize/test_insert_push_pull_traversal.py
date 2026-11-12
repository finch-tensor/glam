from dataclasses import replace

import finch
import numpy as np
import pytest
import scipy.sparse as sp
from finch.algebra import ffuncs
from scipy.sparse.csgraph import shortest_path

from glam.algorithms.bfs import bfs_prgm
from glam.executor import NORMALIZATION_PIPELINE, GlamExecutor
from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import (
    Access,
    Alias,
    PointwiseCall,
    Einsum,
    FixpointLoop,
    IfElse,
    Index,
    Literal,
    While,
    FunctionCall,
    SIZE,
)
from glam.ir.formats import scalar
from glam.passes.core_analyze.loop_analysis import LoopAnalysisPass
from glam.passes.core_analyze.loop_dependence_analysis import LoopDependenceAnalysisPass
from glam.passes.core_analyze.push_pull_analysis import (
    PUSH_PULL_TRANSPOSES,
    PushPullAnalysisPass,
)
from glam.passes.core_normalize.normalize_semiring_einsums import (
    SEMIRING_OPERAND,
    NormalizeSemiringEinsums,
)
from glam.passes.core_optimize.inline_semiring_boolean_operands import (
    InlineSemiringBooleanOperands,
)
from glam.passes.core_optimize.insert_push_pull_traversal import (
    InsertPushPullTraversal,
    einsum_variant_for_order,
    oriented_perm,
    transpose,
)
from glam.passes.core_optimize.loop_ordering import LOOP_ORDER
from glam.passes.passes import GlamPassContext, run_pipeline
from glam.passes.utils import expression_accesses, nested_statements

# BFS with a dense frontier, so visited is not counted.
DENSE_BFS = """
function bfs(G, source)
    nG0 = size(G, 0)
    visited = Tensor(nG0[])
    frontier = Tensor(nG0[])
    frontier[source[]] = true
    level = Tensor(nG0[])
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
nG0: Scalar(0)
"""

i, j, k = Index("i"), Index("j"), Index("k")
B, G, H, T = Alias("B"), Alias("G"), Alias("H"), Alias("T")
frontier, visited = Alias("frontier"), Alias("visited")
VECTOR = "Tensor(Dense(Element(0.0)))"
MATRIX = "Tensor(Dense(SparseList(Element(0.0))))"


def _rewritten(source: str, metadata=None):
    """The function of source after InlineSemiringBooleanOperands, and its
    context."""
    function, formats = GlamParser().parse_glam(source)
    context = GlamPassContext(function, formats, metadata=metadata)
    passes = (
        *NORMALIZATION_PIPELINE,
        LoopAnalysisPass(),
        LoopDependenceAnalysisPass(),
        NormalizeSemiringEinsums(),
        LoopAnalysisPass(),
        LoopDependenceAnalysisPass(),
        PushPullAnalysisPass(),
        InsertPushPullTraversal(),
        InlineSemiringBooleanOperands(),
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
        if (
            isinstance(body, Einsum)
            or (isinstance(body, FunctionCall) and not body.is_allocation)
        )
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
        nG0 = size(G, 0)
        B = Tensor(nG0[])
        Y = Tensor(nG0[])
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
    nG0: Scalar(0)
    """


def _sizes(tns, axis):
    """The size of axis of tns, as _resolved writes it."""
    return PointwiseCall(Literal(SIZE), (tns, axis))


def _resolved(expression, bodies):
    """expression with each scalar which bodies, nested ones included, bind
    to a size, or to the cost InlineSemiringBooleanOperands binds a size of
    an inlined operand to, replaced by what it is bound to."""
    bound = {}
    for body in nested_statements(bodies):
        if isinstance(body, FunctionCall) and body.name == Literal(SIZE):
            bound[body.tns] = _sizes(*body.args)
        elif isinstance(body, Einsum) and not body.idxs and "_size" in body.tns.name:
            bound[body.tns] = body.arg
    return _substitute_bound(expression, bound)


def _substitute_bound(expression, bound):
    match expression:
        case Access(tns, ()) if tns in bound:
            return _substitute_bound(bound[tns], bound)
        case PointwiseCall(op, args):
            return PointwiseCall(op, tuple(_substitute_bound(a, bound) for a in args))
    return expression


def _min(a, b):
    return PointwiseCall(Literal(ffuncs.min), (a, b))


def _at_least_one(cost):
    return PointwiseCall(Literal(ffuncs.max), (cost, Literal(1)))


def _transposes(bodies):
    """The transposes bodies create, in order."""
    return [
        body.tns
        for body in bodies
        if isinstance(body, FunctionCall) and body.name == Literal("transpose")
    ]


def _counts(bodies):
    """The scalar each dimension size of bodies writes, by its tensor and
    level."""
    return {
        (body.args[0], body.args[1].val): Access(body.tns, ())
        for body in bodies
        if isinstance(body, FunctionCall) and body.name == Literal("stored")
    }


def test_bfs_costs_every_level_by_its_tensors():
    function, _ = _rewritten(bfs_prgm)
    bodies = _loop(function).bodies
    (g_t,) = _transposes(bodies)
    counts = _counts(bodies)
    assert set(counts) == {(frontier, 0), (visited, 0), (g_t, 1), (G, 1)}
    unvisited = _sub(_sizes(visited, Literal(0)), counts[visited, 0])
    pull, push = _defining(bodies, "#push_pull_cost")
    # Pulling visits the fewer of the unvisited vertices and the rows of the
    # transpose of G, then the fewer of the frontier and the entries of the
    # transpose per row.
    assert _resolved(pull.arg, function.body.bodies) == PointwiseCall(
        Literal(ffuncs.mul),
        (
            _at_least_one(_min(unvisited, _sizes(g_t, Literal(0)))),
            _at_least_one(_min(counts[frontier, 0], counts[g_t, 1])),
        ),
    )
    # Pushing visits the fewer of the frontier and the rows of G, then the
    # fewer of the unvisited vertices and the entries of G per row.
    assert _resolved(push.arg, function.body.bodies) == PointwiseCall(
        Literal(ffuncs.mul),
        (
            _at_least_one(_min(counts[frontier, 0], _sizes(G, Literal(0)))),
            _at_least_one(_min(unvisited, counts[G, 1])),
        ),
    )


def test_bfs_complement_of_visited_is_inlined():
    function, context = _rewritten(bfs_prgm)
    statements = nested_statements(function.body.bodies)
    assert not any(
        isinstance(body, Einsum) and body.get_metadata(SEMIRING_OPERAND)
        for body in statements
    )
    assert not any(
        alias.name.startswith("#semiring_operand") for alias in context.formats
    )
    (variant, *_) = _leaves(_loop(function).bodies)
    unvisited = PointwiseCall(Literal(ffuncs.logical_not), (Access(visited, (j,)),))
    assert unvisited in variant.arg.args


def test_only_sparse_levels_are_counted():
    function, _ = _rewritten(_matrix_program("Y[i] += B[i] * G[i, j] * H[j, k] * X[k]"))
    counts = _counts(_loop(function).bodies)
    assert (H, 1) in counts
    assert (H, 0) not in counts


def test_bfs_branches_to_the_cheaper_variant():
    function, _ = _rewritten(bfs_prgm)
    bodies = _loop(function).bodies
    pull, push = _defining(bodies, "#push_pull_cost")
    (condition,) = _defining(bodies, "#push_pull_condition")
    assert condition.arg == PointwiseCall(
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
    # The dense frontier costs its extent too, without counting its entries,
    # and so does the complement of the dense visited.
    function, _ = _rewritten(DENSE_BFS)
    bodies = _loop(function).bodies
    assert (frontier, 0) not in _counts(bodies)
    assert (visited, 0) not in _counts(bodies)
    _, push = _defining(bodies, "#push_pull_cost")
    assert _resolved(push.arg, function.body.bodies).args[0] == _at_least_one(
        _min(_sizes(frontier, Literal(0)), _sizes(G, Literal(0)))
    )
    assert _resolved(push.arg, function.body.bodies).args[1] == _at_least_one(
        _min(_sizes(visited, Literal(0)), _counts(bodies)[G, 1])
    )


def test_other_hoisted_operands_stay_materialized():
    # 1.0 + B[i] holds 1.0, the identity of *, so it is hoisted and costed as
    # a dense union operand, and stays computed.
    function, _ = _rewritten(_matrix_program("Y[i] += (1.0 + B[i]) * G[i, j]"))
    bodies = _loop(function).bodies
    (hoisted,) = [body for body in bodies if body.get_metadata(SEMIRING_OPERAND)]
    assert hoisted.arg == PointwiseCall(Literal(ffuncs.add), (Literal(1.0), Access(B, (i,))))
    assert all(
        Access(hoisted.tns, (i,)) in variant.arg.args
        for variant in _leaves(bodies)
    )


def _add(a, b):
    return PointwiseCall(Literal(ffuncs.add), (a, b))


def _sub(a, b):
    return PointwiseCall(Literal(ffuncs.sub), (a, b))


def test_union_costs_every_level_by_the_sum_of_its_tensors():
    # The fills, 0.0, are the identity of +, so each level visits the union
    # of the entries of its tensors, at most the extent of the index.
    function, _ = _rewritten(_matrix_program("Y[j] += B[i] + G[i, j]"))
    bodies = _loop(function).bodies
    (g_t,) = _transposes(bodies)
    counts = _counts(bodies)
    pull, push = _defining(bodies, "#push_pull_cost")
    assert _resolved(pull.arg, function.body.bodies) == PointwiseCall(
        Literal(ffuncs.mul),
        (
            _at_least_one(_sizes(g_t, Literal(0))),
            _at_least_one(
                _min(_add(_sizes(B, Literal(0)), counts[g_t, 1]), _sizes(B, Literal(0)))
            ),
        ),
    )
    assert _resolved(push.arg, function.body.bodies) == PointwiseCall(
        Literal(ffuncs.mul),
        (
            _at_least_one(
                _min(_add(_sizes(B, Literal(0)), _sizes(G, Literal(0))), _sizes(B, Literal(0)))
            ),
            _at_least_one(counts[G, 1]),
        ),
    )


def test_executor_matches_numpy_for_unions():
    rng = np.random.default_rng(2)
    n = 12
    g = sp.random(n, n, density=0.3, random_state=rng).toarray()
    executor = GlamExecutor(
        _matrix_program("Y[j] += B[i] + G[i, j]"),
        optimize="all",
    )
    result = executor(
        {
            "G": [_csr(g)],
            "H": [_csr(g)],
            "L": [finch.asarray(g)],
            "X": [finch.asarray(np.zeros(n))],
            "n": [scalar(3)],
        }
    )

    b = np.zeros(n)
    for _ in range(3):
        b = b.sum() + g.sum(axis=0) + 1.0
    np.testing.assert_allclose(finch.to_numpy(result), b)


@pytest.mark.parametrize("level", ["SparseList", "Dense"])
def test_transpose_of_a_matrix_is_a_custom_constructor(level):
    _, context = _rewritten(DENSE_BFS.replace("Dense(SparseList(", f"Dense({level}("))
    call, fresh = transpose(G, (1, 0), context.formats)
    assert fresh.name.startswith("#G_T")
    assert context.formats[fresh] == context.formats[G]
    assert call == FunctionCall(
        fresh, Literal("transpose"), (G, Literal(1), Literal(0))
    )


@pytest.mark.parametrize(
    "order, perm",
    [((i, j, k), (0, 1, 2)), ((k, i, j), (2, 0, 1)), ((j, k, i), (1, 2, 0))],
)
def test_oriented_perm_reads_the_axes_in_the_order_visited(order, perm):
    assert oriented_perm(Access(T, (i, j, k)), order) == perm


def test_variant_reads_the_transpose_of_tensors_against_storage_order():
    G_T, H_T = Alias("G_T"), Alias("H_T")
    arg = PointwiseCall(Literal(ffuncs.mul), (Access(G, (i, j)), Access(H, (j, k))))
    statement = Einsum(Literal(ffuncs.add), Alias("Y"), (i,), arg)
    transposes = {(G, (1, 0)): G_T, (H, (1, 0)): H_T}
    variant = einsum_variant_for_order(statement, (j, i, k), transposes)
    assert variant.arg.args == (Access(G_T, (j, i)), Access(H, (j, k)))
    assert variant.get_metadata(LOOP_ORDER) == (j, i, k)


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


def test_undeclared_matrix_is_visited_in_storage_order():
    # Only G is declared, so every order visits j before k, as H is only read
    # that way.
    source = _matrix_program("Y[i] += B[i] * G[i, j] * H[j, k] * X[k]")
    function, _ = _rewritten(source, {PUSH_PULL_TRANSPOSES: ["G"]})
    bodies = _loop(function).bodies
    (transpose,) = [
        body
        for body in bodies
        if isinstance(body, FunctionCall) and body.name == Literal("transpose")
    ]
    assert transpose.args[0] == G
    variants = list(_leaves(bodies))
    assert [v.get_metadata(LOOP_ORDER) for v in variants] == [
        (i, j, k),
        (j, i, k),
        (j, k, i),
    ]


def _tensor_program(loop_dependent: str = "") -> str:
    """Y[i] += B[i] * T[i, j, k] * X[k] in a loop of n iterations which then
    sets B to Y + 1, where T is a 3-D tensor and X an invariant vector."""
    return f"""
    function f(T, X, n)
        nT0 = size(T, 0)
        B = Tensor(nT0[])
        Y = Tensor(nT0[])
        t[] = 0
        while t[] < n[]
            Y[i] += B[i] * T[i, j, k] * X[k]
            B[i] = Y[i] + 1.0
            {loop_dependent}
            t[] = t[] + 1
        end
        return B
    end

    T: Tensor(Dense(Dense(SparseList(Element(0.0)))))
    B: {VECTOR}
    X: {VECTOR}
    Y: {VECTOR}
    n: Scalar(0)
    t: Scalar(0)
    nT0: Scalar(0)
    """


def test_3d_tensor_is_read_through_a_transpose_per_orientation():
    function, _ = _rewritten(_tensor_program())
    bodies = _loop(function).bodies
    # Every order but the storage order reads T through its own transpose.
    created = [
        body
        for body in bodies
        if isinstance(body, FunctionCall) and body.name == Literal("transpose")
    ]
    perms = {tuple(axis.val for axis in body.args[1:]) for body in created}
    assert perms == {(0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)}
    for variant in _leaves(bodies):
        order = variant.get_metadata(LOOP_ORDER)
        (read,) = [a for a in expression_accesses(variant.arg) if len(a.idxs) == 3]
        assert read.idxs == order
        assert (read.tns == T) == (order == (i, j, k))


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


@pytest.mark.parametrize("source", (DENSE_BFS, bfs_prgm))
def test_executor_transposes_once_and_matches_scipy(source):
    mat = _bfs_graph()
    executor = GlamExecutor(source, optimize="all")
    # The transpose is moved out of the loop, where it is looked up or copied.
    lookups = [
        body
        for body in executor.core_program.body.bodies
        if isinstance(body, FunctionCall)
        and body.name == Literal("has_transpose")
    ]
    assert len(lookups) == 1

    result = executor(
        {"G": [finch.FiberTensor.from_scipy_csr(mat)], "source": [scalar(0)]}
    )
    depths = shortest_path(mat, unweighted=True, indices=0)
    expected = np.where(np.isfinite(depths), depths + 1, 0)
    np.testing.assert_array_equal(finch.to_numpy(result), expected)


@pytest.mark.parametrize(
    "statement, loop_dependent",
    [
        ("Y[i] += B[i] * G[i, j] * H[j, k] * X[k]", ""),
        ("Y[i] += B[i] * G[i, j] * L[j, k] * X[k]", "L[i, j] = L[i, j] * 0.5"),
    ],
)
def test_executor_matches_numpy_for_matrix_chains(
    statement, loop_dependent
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


def _dense_dense_sparse_list(arr):
    """arr as a Dense(Dense(SparseList)) tensor: the CSR matrix of its rows
    of the last axis, with the dense level of those rows split in two."""
    n0, n1, _ = arr.shape
    rows = _csr(arr.reshape(n0 * n1, -1)).lvl
    dimension = type(rows.dimension)
    middle = replace(rows, dimension=dimension(n1))
    return finch.FiberTensor(replace(rows, lvl=middle, dimension=dimension(n0)))


def test_executor_matches_numpy_for_3d_tensors():
    rng = np.random.default_rng(2)
    n = 6
    t = rng.random((n, n, n)) * (rng.random((n, n, n)) < 0.3)
    x = rng.random(n)
    executor = GlamExecutor(
        _tensor_program(), optimize="all"
    )
    result = executor(
        {"T": [_dense_dense_sparse_list(t)], "X": [finch.asarray(x)], "n": [scalar(3)]}
    )

    b = np.zeros(n)
    for _ in range(3):
        b = b * np.einsum("ijk,k->i", t, x) + 1.0
    np.testing.assert_allclose(finch.to_numpy(result), b)
