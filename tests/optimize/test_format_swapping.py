import finch
import numpy as np
import pytest
import scipy.sparse as sp
from finch.algebra import ffuncs
from finch.compile_jl.julia import jl


from glam.executor import CORE_STATIC_PIPELINE, GlamExecutor
from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import (
    Access,
    Alias,
    Break,
    PointwiseCall,
    Einsum,
    IfElse,
    Literal,
    While,
    FunctionCall,
    SIZE,
)
from glam.ir.formats import level_names
from glam.passes.core_analyze.liveness_analysis import get_variables_in_expr
from glam.passes.core_optimize.format_swapping import DEFAULT_FORMAT_SWAP_DENSITY
from glam.passes.passes import GlamPassContext, run_pipeline
from glam.passes.utils import nested_statements

X = Alias("X")
DENSE = "Tensor(Dense(Dense(Element(0.0))))"

# Halves the entries of A until at most 50 are above 1, so X goes from
# dense to sparse.
DECAY = """
function decay(A)
    nA0 = size(A, 0)
    nA1 = size(A, 1)
    X = Tensor(nA0, nA1)
    X[k, j] = A[k, j]
    count[] = 51
    while (count[] > 50)
        X[k, j] = where(X[k, j] > 1.0, X[k, j] * 0.5, 0.0)
        count[] += X[k, j] != 0.0
    end
    return X
end

A: Tensor(Dense(Dense(Element(0.0))))
X: %s
count: Scalar(0)
nA0: Scalar(0)
nA1: Scalar(0)
"""


def _from_julia(tns):
    # Julia orders the dimensions of the tensor in reverse.
    return np.asarray(jl.Array(tns.raw_julia_obj)).T


def _csr(mat):
    mat = sp.csr_matrix(mat)
    mat.sort_indices()
    mat.indices = mat.indices.astype(np.int64)
    mat.indptr = mat.indptr.astype(np.int64)
    return finch.FiberTensor.from_scipy_csr(mat)


def _sparse(level: str) -> str:
    return f"Tensor(Dense({level}(Element(0.0))))"


# Masks X by the sparse B, so X goes from dense to sparse.
MASK = """
function mask(A, B)
    nA0 = size(A, 0)
    nA1 = size(A, 1)
    X = Tensor(nA0, nA1)
    X[k, j] = A[k, j]
    t[] = 0
    while (t[] < 3)
        X[k, j] = X[k, j] * B[k, j]
        t[] = t[] + 1
    end
    return X
end

A: Tensor(Dense(Dense(Element(0.0))))
B: Tensor(Dense(SparseList(Element(0.0))))
X: %s
t: Scalar(0)
nA0: Scalar(0)
nA1: Scalar(0)
"""


def _rewritten(formats: str, source: str = MASK):
    """The core program of source with the formats of X, after
    FormatSwapping, and its context."""
    parser = GlamParser()
    function, fmts = parser.parse_glam(source % formats)
    context = GlamPassContext(
        function, fmts, alternate_formats=parser.alternate_formats
    )
    return run_pipeline(CORE_STATIC_PIPELINE, function, context), context


def _named(bodies, prefix: str):
    """The statements of bodies, and those nested in them, which define an
    alias named with prefix."""
    return [
        body
        for body in nested_statements(bodies)
        if isinstance(body, (Einsum, FunctionCall))
        and body.tns.name.startswith(prefix)
    ]


def _loop(function):
    return next(body for body in function.body.bodies if isinstance(body, While))


def test_buffers_of_both_formats_are_created_before_the_loop():
    function, context = _rewritten(f"{DENSE} | {_sparse('SparseList')}")
    bodies = function.body.bodies

    (alt,) = [
        body
        for body in bodies
        if isinstance(body, FunctionCall)
        and body.is_allocation
        and body.tns.name.startswith("#X_alt")
    ]
    assert level_names(context.formats[alt.tns]) == ("Dense", "SparseList")
    (flag,) = _named(bodies[: bodies.index(alt) + 2], "#X_in_dense")
    # X, which is dense, holds X before the loop.
    assert flag.arg == Literal(True)

    # The loop is not peeled, as its first write is estimated too.
    loop = _loop(function)
    assert not any(isinstance(body, (While, Break)) for body in loop.bodies)

    # After the loop, X is copied back from the sparse buffer if it holds X.
    in_alt, copy = bodies[bodies.index(loop) + 1 : bodies.index(loop) + 3]
    assert in_alt.arg == PointwiseCall(Literal(ffuncs.logical_not), (Access(flag.tns, ()),))
    assert copy.cond == Access(in_alt.tns, ())
    (back,) = copy.if_bodies
    assert back.tns == X and back.arg.tns == alt.tns


def test_writes_write_the_buffer_their_estimate_suits():
    function, _ = _rewritten(f"{DENSE} | {_sparse('SparseList')}")
    loop = _loop(function)
    assert not _named(loop.bodies, "#X_nnz")

    (holder, flag) = loop.bodies[:2]
    assert holder.cond.tns.name.startswith("#X_in_dense")
    assert flag.tns == holder.cond.tns

    # Held densely, the estimate is the fewer of the entries X holds, as
    # X mul= B updates X in place, those of B, which it intersects with, and
    # the size of X. The dense buffer is registered, so the entries X holds
    # are its nnz. The counts of B are loop invariant, so they are made
    # before the loop.
    sizes = {
        body.tns: body.args
        for body in holder.if_bodies
        if isinstance(body, FunctionCall) and body.name == Literal(SIZE)
    }
    stored = {
        body.tns: body.args
        for body in function.body.bodies
        if isinstance(body, FunctionCall) and body.name == Literal("stored")
    }
    *counts, estimate, use_dense, branch = [
        body
        for body in holder.if_bodies
        if not (isinstance(body, FunctionCall) and body.name == Literal(SIZE))
    ]
    assert [(count.name, count.args) for count in counts] == [
        (Literal("nnz"), (X, Literal(0))),
        (Literal("nnz"), (X, Literal(1))),
    ]
    assert estimate.arg.op == Literal(ffuncs.min)
    intersection, size = estimate.arg.args
    held, cost = intersection.args
    assert intersection.op == Literal(ffuncs.min)
    assert held == PointwiseCall(
        Literal(ffuncs.mul), tuple(Access(count.tns, ()) for count in counts)
    )
    assert {stored[alias][0] for alias in get_variables_in_expr(cost)} == {
        Alias("B")
    }
    assert size.op == Literal(ffuncs.mul)
    assert [sizes[extent.tns] for extent in size.args] == [
        (X, Literal(0)),
        (X, Literal(1)),
    ]
    assert use_dense.arg.args[0] == Access(estimate.tns, ())
    assert flag.arg == Access(use_dense.tns, ())
    assert branch.cond == Access(use_dense.tns, ())

    # A dense estimate updates X in place, then reads the entries it left
    # and copies X to the sparse buffer unless enough are.
    write, *recheck, to_sparse = branch.if_bodies
    assert write.tns == X and write.is_inplace
    assert [
        body.args for body in recheck if isinstance(body, FunctionCall)
        and body.name == Literal("nnz")
    ] == [(X, Literal(0)), (X, Literal(1))]
    assert _named(recheck, use_dense.tns.name)
    (copy,) = to_sparse.if_bodies
    assert copy.tns.name.startswith("#X_alt") and copy.arg.tns == X

    # A sparse one writes the sparse buffer from X, which keeps X there.
    (write,) = branch.else_bodies
    alt = write.tns
    assert alt != X and write.op == Literal(ffuncs.overwrite)
    assert Access(X, write.idxs) in write.arg.args

    # Held sparsely, the estimate reads the positions the sparse buffer
    # stores.
    counts = [
        body.args[0]
        for body in holder.else_bodies
        if isinstance(body, FunctionCall)
    ]
    assert counts.count(alt) == 2


def test_dense_in_place_unions_stay_dense():
    # or= with fill false only grows X, so held densely X stays dense without
    # an estimate.
    function, _ = _rewritten(
        "Tensor(Dense(Element(false))) | Tensor(SparseList(Element(false)))",
        GROW,
    )
    holder = next(
        body
        for body in _loop(function).bodies
        if isinstance(body, IfElse) and body.cond.tns.name.startswith("#X_in_dense")
    )
    write, use_dense = holder.if_bodies
    assert write.tns == X and write.is_inplace
    assert use_dense.arg == Literal(True)
    assert _named(holder.else_bodies, "#X_est")


# Grows X by B each iteration.
GROW = """
function grow(B, n)
    nB0 = size(B, 0)
    X = Tensor(nB0)
    t[] = 0
    while (t[] < n[])
        X[i] or= B[i]
        t[] = t[] + 1
    end
    return X
end

B: Tensor(SparseList(Element(false)))
X: %s
n: Scalar(0)
t: Scalar(0)
nB0: Scalar(0)
"""


# X mul= B updates X in place, which a SparseList cannot be.
@pytest.mark.parametrize("dense_first", (True, False), ids=("dense_first", "sparse_first"))
def test_masked_tensors_hold_the_values_of_one_format(dense_first):
    level = "SparseByteMap"
    rng = np.random.default_rng(0)
    a = rng.uniform(1, 2, size=(40, 300))
    b = np.where(rng.uniform(size=(40, 300)) < 0.02, 0.5, 0.0)
    formats = (
        f"{DENSE} | {_sparse(level)}" if dense_first else f"{_sparse(level)} | {DENSE}"
    )
    executor = GlamExecutor(MASK % formats)
    result = executor(
        {"A": [finch.asarray(a)], "B": [_csr(b)]}
    )
    np.testing.assert_allclose(_from_julia(result), a * b**3)


@pytest.mark.parametrize("level", ("SparseList", "SparseByteMap"))
@pytest.mark.parametrize("dense_first", (True, False), ids=("dense_first", "sparse_first"))
def test_swapped_tensors_hold_the_values_of_one_format(
    level, dense_first
):
    rng = np.random.default_rng(0)
    values = 2.0 ** rng.uniform(0, 12, size=(40, 300))
    # A tail of fewer than 1% of the entries outlives the others and dies off
    # slowly, so the last iterations write X sparse.
    values[3, :100] = 2.0 ** (12 + np.arange(100) / 5)
    A = finch.asarray(values)
    formats = (
        f"{DENSE} | {_sparse(level)}" if dense_first else f"{_sparse(level)} | {DENSE}"
    )

    expected = GlamExecutor(DECAY % DENSE)(
        {"A": [A]}
    )
    executor = GlamExecutor(DECAY % formats)
    result = executor({"A": [A]})

    assert np.array_equal(_from_julia(result), finch.to_numpy(expected))
    assert np.count_nonzero(_from_julia(result)) == 49


def _thresholds(function):
    """The density thresholds of the tests the loop of function runs."""
    return {
        body.arg.args[1].args[0].val
        for body in _named(_loop(function).bodies, "#X_use_dense")
        if isinstance(body.arg, PointwiseCall)
    }


@pytest.mark.parametrize(
    "metadata, expected",
    (({}, DEFAULT_FORMAT_SWAP_DENSITY), ({"format_swap_density": 0.25}, 0.25)),
)
def test_the_density_threshold_is_given_or_the_default(metadata, expected):
    executor = GlamExecutor(
        MASK % f"{DENSE} | {_sparse('SparseList')}",
        metadata=metadata,
    )
    assert _thresholds(executor.core_program) == {expected}


@pytest.mark.parametrize("density", (0, -0.5, 1.5, True, "0.1"))
def test_invalid_density_thresholds_are_rejected(density):
    with pytest.raises(ValueError, match="format_swap_density"):
        GlamExecutor(
            DECAY % f"{DENSE} | {_sparse('SparseList')}",
            metadata={"format_swap_density": density},
        )


@pytest.mark.parametrize("density", (0.001, 0.5))
def test_swapped_tensors_hold_the_same_values_at_any_threshold(density):
    rng = np.random.default_rng(0)
    values = 2.0 ** rng.uniform(0, 12, size=(40, 300))
    values[3, :100] = 2.0 ** (12 + np.arange(100) / 5)
    A = finch.asarray(values)

    expected = GlamExecutor(DECAY % DENSE)({"A": [A]})
    result = GlamExecutor(
        DECAY % f"{DENSE} | {_sparse('SparseList')}",
        metadata={"format_swap_density": density},
    )({"A": [A]})
    assert np.array_equal(_from_julia(result), finch.to_numpy(expected))
