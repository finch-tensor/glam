import finch
import numpy as np
import pytest
import scipy.sparse as sp
from finch.algebra import ffuncs
from scipy.sparse.csgraph import shortest_path

from glam.executor import NORMALIZATION_PIPELINE, GlamExecutor
from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import (
    Access,
    Alias,
    Allocation,
    Call,
    CustomKernelCall,
    Einsum,
    IfElse,
    Index,
    Literal,
    While,
)
from glam.ir.formats import scalar
from glam.passes.core_analyze.loop_analysis import LoopAnalysisPass
from glam.passes.core_analyze.loop_dependence_analysis import LoopDependenceAnalysisPass
from glam.passes.core_optimize.insert_push_pull_traversal import (
    Candidate,
    InsertPushPullTraversal,
    is_push_pull_candidate,
    storage_order_variant,
    transposed_variant,
)
from glam.passes.core_optimize.loop_ordering import LOOP_ORDER
from glam.passes.passes import GlamPassContext, run_pipeline

BFS = """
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
G, frontier, visited = Alias("G"), Alias("frontier"), Alias("visited")
VECTOR = "Tensor(Dense(Element(0.0)))"
MATRIX = "Tensor(Dense(SparseList(Element(0.0))))"
CUBE = "Tensor(Dense(Dense(Dense(Element(0.0)))))"


def _analyzed(source: str):
    """The normalized function of source, its context with loop dependence
    analyzed, and the loop dependence."""
    function, formats = GlamParser().parse_glam(source)
    context = GlamPassContext(function, formats)
    passes = (*NORMALIZATION_PIPELINE, LoopAnalysisPass(), LoopDependenceAnalysisPass())
    function = run_pipeline(passes, function, context)
    return function, context, context.get_result(LoopDependenceAnalysisPass)


def _loop(function):
    return next(body for body in function.body.bodies if isinstance(body, While))


def _statements(function):
    """The statements of function, and those of its loops."""
    for body in function.body.bodies:
        yield body
        if isinstance(body, While):
            yield from body.bodies


def _program(body: str) -> str:
    """A function of the matrix G, the cube C and the scalar n, whose body
    may use the vectors B, X, Y and the scalar t."""
    return (
        f"function f(G, C, n)\n{body}\nend\n"
        f"G: {MATRIX}\nC: {CUBE}\nB: {VECTOR}\nX: {VECTOR}\nY: {VECTOR}\n"
        "n: Scalar(0)\nt: Scalar(0)\n"
    )


def _in_loop(statement: str) -> str:
    """statement in a loop which redefines B."""
    return _program(
        f"""
        B = Tensor(size(G, 0))
        X = Tensor(size(G, 0))
        Y = Tensor(size(G, 0))
        t[] = 0
        while t[] < n[]
            {statement}
            B[i] = B[i] + 1.0
            t[] = t[] + 1
        end
        """
    )


def _candidate_of(source: str, position: int = 0):
    function, context, loop_dependence = _analyzed(source)
    statement = _loop(function).bodies[position]
    assert is_push_pull_candidate(statement, loop_dependence, context.formats)
    return Candidate.from_statement(statement, loop_dependence), context


def _bfs_candidate(source: str = BFS):
    function, context, loop_dependence = _analyzed(source)
    statement = next(
        body
        for body in _loop(function).bodies
        if isinstance(body, Einsum) and body.tns.name.startswith("#frontier")
    )
    assert is_push_pull_candidate(statement, loop_dependence, context.formats)
    return Candidate.from_statement(statement, loop_dependence), context


def test_bfs_frontier_update_is_a_candidate():
    candidate, _ = _bfs_candidate()
    assert candidate.loop_invariant_matrix == Access(G, (i, j))
    assert candidate.filters_idx0 == (Access(frontier, (i,)),)
    assert candidate.filters_idx1 == (
        Call(Literal(ffuncs.logical_not), (Access(visited, (j,)),)),
    )


@pytest.mark.parametrize(
    "source",
    [
        # Outside of a loop.
        _program("X = Tensor(size(G, 0))\nX[j] += G[i, j] * G[i, j]"),
        # Not a reduction.
        _in_loop("X[i] = B[i] * 2.0"),
        # Only loop dependent operands.
        _in_loop("X[i] += B[i] * B[i]"),
        # Only vectors are loop invariant.
        _in_loop("X[i] += B[i] * Y[i]"),
        # The fills, 0.0, don't annihilate +, so + is not an intersection.
        _in_loop("X[j] += B[i] + G[i, j]"),
        # A tensor of three dimensions.
        _in_loop("X[i] += C[i, j, k] * B[i]"),
        # No filter on j.
        _in_loop("X[j] += B[i] * G[i, j]"),
    ],
)
def test_other_statements_are_not_candidates(source):
    function, context, loop_dependence = _analyzed(source)
    statements = [
        body
        for body in _statements(function)
        if isinstance(body, Einsum) and body.tns == Alias("X")
    ]
    assert statements
    for statement in statements:
        assert not is_push_pull_candidate(statement, loop_dependence, context.formats)


def test_variant_reads_a_custom_transpose_out_of_storage_order():
    candidate, context = _bfs_candidate()
    transpose, transposed = transposed_variant(candidate, context.formats)
    fresh = transpose.tns
    assert fresh.name.startswith("#G_T")
    assert context.formats[fresh] == context.formats[G]
    assert transpose == CustomKernelCall(fresh, Literal("transpose"), (G,))
    assert Access(fresh, (j, i)) in transposed.arg.args[0].args
    assert transposed.get_metadata(LOOP_ORDER) == (j, i)

    storage_order = storage_order_variant(candidate)
    assert storage_order == candidate.statement
    assert storage_order.get_metadata(LOOP_ORDER) == (i, j)


def test_variant_copies_a_dense_matrix_into_its_transpose():
    dense = BFS.replace(
        "G: Tensor(Dense(SparseList(Element(false))))",
        "G: Tensor(Dense(Dense(Element(false))))",
    )
    candidate, context = _bfs_candidate(dense)
    *sizes, allocation, transpose, transposed = transposed_variant(
        candidate, context.formats
    )
    fresh = transpose.tns
    assert fresh.name.startswith("#G_T")
    assert context.formats[fresh] == context.formats[G]
    assert [size.arg.args[1] for size in sizes] == [Literal(1), Literal(0)]
    assert allocation == Allocation(
        fresh, tuple(Access(size.tns, ()) for size in sizes)
    )
    assert transpose == Einsum(Literal(ffuncs.overwrite), fresh, (j, i), Access(G, (i, j)))
    assert Access(fresh, (j, i)) in transposed.arg.args[0].args


def test_branch_compares_the_fewest_nonzeros_of_the_filters_on_each_index():
    # B[j] and X[j] both filter j, so the count on j is their minimum.
    function, context, _ = _analyzed(
        _in_loop("Y[i] += B[i] * G[i, j] * B[j] * X[j]\n            X[i] = X[i] + 1.0")
    )
    rewritten = InsertPushPullTraversal().run(function, context)
    bodies = _loop(rewritten).bodies
    branch = next(body for body in bodies if isinstance(body, IfElse))
    *_, nnz_bj, nnz_xj, nnz_bi, extent, condition = bodies[: bodies.index(branch)]
    fewest_b = Call(
        Literal(ffuncs.min), (Access(nnz_bj.tns, ()), Access(nnz_xj.tns, ()))
    )
    # Y[i] reduces over j, which the storage order variant visits innermost,
    # so it is also taken when the filters on j are denser than 0.1.
    density = Call(Literal(ffuncs.truediv), (fewest_b, Access(extent.tns, ())))
    dense = Call(Literal(ffuncs.gt), (density, Literal(0.1)))
    assert extent.arg.args == (Alias("B"), Literal(0))
    assert condition.arg == Call(
        Literal(ffuncs.logical_and),
        (
            Call(Literal(ffuncs.logical_not), (dense,)),
            Call(Literal(ffuncs.lt), (fewest_b, Access(nnz_bi.tns, ()))),
        ),
    )


def test_pass_branches_on_nonzero_counts():
    function, context, _ = _analyzed(BFS)
    rewritten = InsertPushPullTraversal().run(function, context)
    bodies = _loop(rewritten).bodies
    branch = next(body for body in bodies if isinstance(body, IfElse))
    *_, count_a, count_b, extent, condition = bodies[: bodies.index(branch)]
    # frontier[j] reduces over i, which the transposed variant visits
    # innermost, so it is also taken when the frontier is denser than 0.1.
    density = Call(
        Literal(ffuncs.truediv), (Access(count_b.tns, ()), Access(extent.tns, ()))
    )
    assert condition.arg == Call(
        Literal(ffuncs.logical_or),
        (
            Call(Literal(ffuncs.gt), (density, Literal(0.1))),
            Call(
                Literal(ffuncs.lt), (Access(count_a.tns, ()), Access(count_b.tns, ()))
            ),
        ),
    )
    assert branch.cond == Access(condition.tns, ())
    assert count_a.op == Literal(ffuncs.add) and count_a.idxs == ()
    *_, transposed = branch.if_bodies
    (storage_order,) = branch.else_bodies
    assert transposed.get_metadata(LOOP_ORDER) == (j, i)
    assert storage_order.get_metadata(LOOP_ORDER) == (i, j)


@pytest.mark.parametrize("use_interpreter", (True, False))
def test_executor_transposes_once_and_matches_scipy(use_interpreter):
    rng = np.random.default_rng(0)
    n = 60
    mat = sp.random(n, n, density=0.05, random_state=rng, format="csr")
    mat = (mat + mat.T).astype(bool).tocsr()
    mat.sort_indices()
    # The kernels are compiled for Int64 coordinates.
    mat.indices = mat.indices.astype(np.int64)
    mat.indptr = mat.indptr.astype(np.int64)

    executor = GlamExecutor(BFS, optimize=True, use_interpreter=use_interpreter)
    # The transpose is moved out of the loop.
    transposes = [
        body
        for body in executor.core_program.body.bodies
        if isinstance(body, CustomKernelCall) and body.tns.name.startswith("#G_T")
    ]
    assert len(transposes) == 1

    result = executor(finch.FiberTensor.from_scipy_csr(mat), scalar(0))
    depths = shortest_path(mat, unweighted=True, indices=0)
    expected = np.where(np.isfinite(depths), depths + 1, 0)
    np.testing.assert_array_equal(finch.to_numpy(result), expected)
