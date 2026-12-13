import math

import finch
import numpy as np
import pytest
import scipy.sparse as sp
from finch.compile_jl.interop import tensor_to_jl
from finch.compile_jl.julia import jl
from finch.compile_jl.runtime import JuliaOwnedTensor
from scipy.sparse.csgraph import shortest_path

from glam.algorithms import multi_source_sssp_prgm
from glam.executor import NORMALIZATION_PIPELINE, GlamExecutor
from glam.frontend.lark.parser import GlamParser
from finch.algebra import as_fill, ffuncs

from glam.ir.core_nodes import Access, Alias, Body, PointwiseCall, IfElse, Index, Literal
from glam.ir.formats import fiber_ftype, scalar
from glam.passes.core_optimize.delta_stepping import (
    DELTA_STEPPING_DELTA,
    find_candidates,
    heavy_condition,
    translation_precondition,
)
from glam.passes.passes import GlamPassContext, run_pipeline

# The pass only runs when the user gives delta.
GIVEN_DELTA = {DELTA_STEPPING_DELTA: 2.0}

SSSP_BASIC = """
function sssp_basic(G, source)
    nG0 = size(G, 0)
    D = Tensor(nG0)
    D_new = Tensor(nG0)
    D[i] = Inf
    D[source[]] = 0.0
    fixpoint(D)
        D_new[j] min= D[i] + G[i, j]
        D[i] = min(D_new[i], D[i])
    end
    return D
end

G: Tensor(Dense(SparseList(Element(Inf))))
source: Scalar(0)
D: Tensor(Dense(Element(Inf)))
D_new: Tensor(Dense(Element(Inf)))
nG0: Scalar(0)
"""

WIDEST_PATH = """
function widest(G, source)
    nG0 = size(G, 0)
    W = Tensor(nG0)
    W_new = Tensor(nG0)
    W[i] = 0.0
    W[source[]] = 10.0
    fixpoint(W)
        W_new[j] max= min(W[i], G[i, j])
        W[i] = max(W_new[i], W[i])
    end
    return W
end

G: Tensor(Dense(Dense(Element(0.0))))
source: Scalar(0)
W: Tensor(Dense(Element(0.0)))
W_new: Tensor(Dense(Element(-Inf)))
nG0: Scalar(0)
"""


def _relaxation(update: str, extra: str = "") -> str:
    """A loop relaxing D with update, followed by the statements extra."""
    return f"""
function f(G, source)
    nG0 = size(G, 0)
    D = Tensor(nG0)
    D_new = Tensor(nG0)
    D[i] = Inf
    D[source[]] = 0.0
    fixpoint(D)
        D_new[j] min= {update}
        D[i] = min(D_new[i], D[i])
        {extra}
    end
    return D
end

G: Tensor(Dense(Dense(Element(Inf))))
source: Scalar(0)
D: Tensor(Dense(Element(Inf)))
D_new: Tensor(Dense(Element(Inf)))
nG0: Scalar(0)
"""


def _csr_inf(dense):
    """A Dense(SparseList(Element(Inf))) tensor of the finite entries of dense."""
    rows, cols = np.nonzero(np.isfinite(dense))
    mat = sp.csr_matrix((dense[rows, cols], (rows, cols)), shape=dense.shape)
    mat.sort_indices()
    mat.indices = mat.indices.astype(np.int64)
    mat.indptr = mat.indptr.astype(np.int64)
    tns = finch.FiberTensor.from_scipy_csr(mat)
    tns = tns.with_fill(as_fill(np.float64(math.inf)))
    return JuliaOwnedTensor(tns.ftype, tns.shape, lambda _: None, tensor_to_jl(tns), False)


def _dense(tns):
    """tns as a numpy array, read through Julia."""
    raw = getattr(tns, "raw_julia_obj", None)
    if raw is None:
        raw = tensor_to_jl(tns)
    return np.asarray(jl.Array(raw)).T


def _candidates(source: str):
    function, formats = GlamParser().parse_glam(source)
    context = GlamPassContext(function, formats)
    function = run_pipeline(NORMALIZATION_PIPELINE, function, context)
    return find_candidates(function, context.formats)


def _weights(n: int, p: float, seed: int, negative: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    weights = np.where(rng.random((n, n)) < p, rng.uniform(0.1, 5.0, (n, n)), math.inf)
    np.fill_diagonal(weights, math.inf)
    if negative:
        # A DAG, so the negative weights make no negative cycles.
        weights = np.where(np.triu(np.ones((n, n)), 1) > 0, weights - 1.0, math.inf)
    return weights


def test_sssp_basic_is_rewritten_and_matches():
    base = GlamExecutor(SSSP_BASIC, optimize="")
    delta = GlamExecutor(SSSP_BASIC, optimize="delta-step", metadata=GIVEN_DELTA)
    # The rewrite runs behind a guard that the weights are non-negative.
    assert any(isinstance(s, IfElse) for s in delta.core_program.body.bodies)
    # (min, +) is a semiring whose zero is the fill of G, so G is split.
    assert "#G_L" in str(delta.core_program) and "#G_H" in str(delta.core_program)
    for seed in range(3):
        for negative in (False, True):
            weights = _weights(30, 0.15, seed, negative)
            expected = _dense(base({"G": [_csr_inf(weights)], "source": [scalar(0)]}))
            actual = _dense(delta({"G": [_csr_inf(weights)], "source": [scalar(0)]}))
            np.testing.assert_allclose(actual, expected)
            if not negative:
                reference = shortest_path(
                    np.where(np.isfinite(weights), weights, 0), indices=0
                )
                np.testing.assert_allclose(actual, reference)


def _sources(sources, n):
    """A Dense(SparseList) tensor whose row k marks the vertex sources[k]."""
    mat = sp.csr_matrix(
        (np.ones(len(sources), dtype=bool), (range(len(sources)), sources)),
        shape=(len(sources), n),
    )
    mat.indices = mat.indices.astype(np.int64)
    mat.indptr = mat.indptr.astype(np.int64)
    return finch.FiberTensor.from_scipy_csr(mat)


def test_multi_source_sssp_is_rewritten_and_matches():
    base = GlamExecutor(multi_source_sssp_prgm, optimize="")
    delta = GlamExecutor(
        multi_source_sssp_prgm, optimize="delta-step", metadata=GIVEN_DELTA
    )
    # The batch index of D leaves the loop a candidate, so it is rewritten
    # and G is split as in single source SSSP.
    assert any(isinstance(s, IfElse) for s in delta.core_program.body.bodies)
    assert "#G_L" in str(delta.core_program) and "#G_H" in str(delta.core_program)
    sources = [0, 3, 7]
    for seed in range(3):
        for negative in (False, True):
            weights = _weights(30, 0.15, seed, negative)
            args = {"G": [_csr_inf(weights)], "S": [_sources(sources, 30)]}
            expected = _dense(base(args))
            args = {"G": [_csr_inf(weights)], "S": [_sources(sources, 30)]}
            actual = _dense(delta(args))
            np.testing.assert_allclose(actual, expected)
            if not negative:
                reference = shortest_path(
                    np.where(np.isfinite(weights), weights, 0), indices=sources
                )
                np.testing.assert_allclose(actual, reference)


@pytest.mark.parametrize(
    "metadata", ({}, {"delta_stepping_delta": 0.5}, {"delta_stepping_delta": 100.0})
)
def test_sssp_is_rewritten_only_with_a_given_delta(metadata):
    base = GlamExecutor(SSSP_BASIC, optimize="")
    delta = GlamExecutor(SSSP_BASIC, optimize="delta-step", metadata=metadata)
    program = str(delta.core_program)
    # Without a given delta the program is left unchanged, and otherwise
    # the buckets are as wide as the delta given.
    assert any(isinstance(s, IfElse) for s in delta.core_program.body.bodies) == bool(
        metadata
    )
    given = metadata.get(DELTA_STEPPING_DELTA)
    definitions = [
        line.strip()
        for line in program.splitlines()
        if line.strip().startswith("#delta")
    ]
    if given is None:
        assert not definitions
    else:
        (definition,) = definitions
        assert definition.endswith(f"[] overwrite= {float(given)}")
    for seed in range(3):
        weights = _weights(30, 0.15, seed)
        expected = _dense(base({"G": [_csr_inf(weights)], "source": [scalar(0)]}))
        actual = _dense(delta({"G": [_csr_inf(weights)], "source": [scalar(0)]}))
        np.testing.assert_allclose(actual, expected)


def test_sssp_splits_only_when_some_edge_is_heavy():
    delta = GlamExecutor(SSSP_BASIC, optimize="delta-step", metadata=GIVEN_DELTA)
    (guarded,) = [s for s in delta.core_program.body.bodies if isinstance(s, IfElse)]
    (branch,) = [s for s in guarded.if_bodies if isinstance(s, IfElse)]
    # When every edge is light the loop runs on G, and otherwise on G_L and G_H.
    assert "eq(G[i, j], inf)" in str(Body(guarded.if_bodies))
    assert "#G_L" not in str(Body(branch.if_bodies))
    assert "#G_L" in str(Body(branch.else_bodies))


def test_sssp_without_edges_reaches_only_the_source():
    delta = GlamExecutor(SSSP_BASIC, optimize="delta-step", metadata=GIVEN_DELTA)
    weights = np.full((5, 5), math.inf)
    actual = _dense(delta({"G": [_csr_inf(weights)], "source": [scalar(0)]}))
    np.testing.assert_allclose(actual, [0.0, math.inf, math.inf, math.inf, math.inf])


@pytest.mark.parametrize(
    "metadata",
    ({"delta": 1.0}, {"delta_stepping_delta": 0}, {"delta_stepping_delta": "2"}),
)
def test_invalid_metadata_is_rejected(metadata):
    with pytest.raises(ValueError):
        GlamExecutor(SSSP_BASIC, optimize="delta-step", metadata=metadata)


def test_widest_path_walks_buckets_downwards():
    base = GlamExecutor(WIDEST_PATH, optimize="")
    delta = GlamExecutor(WIDEST_PATH, optimize="delta-step", metadata=GIVEN_DELTA)
    # min is monotonic without a condition, so there is no guard.
    assert not any(isinstance(s, IfElse) for s in delta.core_program.body.bodies)
    assert "sub(#start" in str(delta.core_program)
    # A heavy edge of min(x, G) can stay in its bucket, so G is not split.
    assert "#G_L" not in str(delta.core_program)
    for seed in range(3):
        rng = np.random.default_rng(seed)
        widths = np.where(rng.random((25, 25)) < 0.2, rng.uniform(0.5, 9.0, (25, 25)), 0.0)
        graph = fiber_ftype(("Dense", "Dense"), np.float64(0.0)).from_numpy
        expected = _dense(base({"G": [graph(widths)], "source": [scalar(0)]}))
        actual = _dense(delta({"G": [graph(widths)], "source": [scalar(0)]}))
        np.testing.assert_allclose(actual, expected)


LONGEST_PATH = """
function longest(G, source)
    nG0 = size(G, 0)
    L = Tensor(nG0)
    L_new = Tensor(nG0)
    L[i] = -Inf
    L[source[]] = 0.0
    fixpoint(L)
        L_new[j] max= L[i] + G[i, j]
        L[i] = max(L_new[i], L[i])
    end
    return L
end

G: Tensor(Dense(Dense(Element(-Inf))))
source: Scalar(0)
L: Tensor(Dense(Element(-Inf)))
L_new: Tensor(Dense(Element(-Inf)))
nG0: Scalar(0)
"""

WHILE_RELAXATION = """
function f(G, source)
    nG0 = size(G, 0)
    D = Tensor(nG0)
    D_new = Tensor(nG0)
    D[i] = Inf
    D[source[]] = 0.0
    t[] = 0
    while (t[] < nG0[])
        D_new[j] min= D[i] + G[i, j]
        D[i] = min(D_new[i], D[i])
        t[] = t[] + 1
    end
    return D
end

G: Tensor(Dense(Dense(Element(Inf))))
source: Scalar(0)
t: Scalar(0)
D: Tensor(Dense(Element(Inf)))
D_new: Tensor(Dense(Element(Inf)))
nG0: Scalar(0)
"""


def test_longest_path_walks_buckets_downwards_behind_a_guard():
    base = GlamExecutor(LONGEST_PATH, optimize="")
    delta = GlamExecutor(LONGEST_PATH, optimize="delta-step", metadata=GIVEN_DELTA)
    # max is extensive, so x + G must be intensive, which needs G <= 0.
    assert any(isinstance(s, IfElse) for s in delta.core_program.body.bodies)
    assert "#G_H" in str(delta.core_program)
    graph = fiber_ftype(("Dense", "Dense"), np.float64(-math.inf)).from_numpy
    for seed in range(3):
        for positive in (False, True):
            rng = np.random.default_rng(seed)
            weights = rng.uniform(-5.0, -0.1, (25, 25))
            if positive:
                weights = -weights
            # A DAG, so the positive weights make no positive cycles.
            dag = np.where(rng.random((25, 25)) < 0.2, weights, -math.inf)
            dag = np.where(np.triu(np.ones((25, 25)), 1) > 0, dag, -math.inf)
            expected = _dense(base({"G": [graph(dag)], "source": [scalar(0)]}))
            actual = _dense(delta({"G": [graph(dag)], "source": [scalar(0)]}))
            np.testing.assert_allclose(actual, expected)


def test_relaxation_is_a_candidate():
    (candidate,) = _candidates(_relaxation("D[i] + G[i, j]")).values()
    assert str(candidate.precondition) == str(
        PointwiseCall(Literal(ffuncs.le), (Literal(0), Access(Alias("G"), (Index("i"), Index("j")))))
    )


@pytest.mark.parametrize(
    "update, weight",
    [("D[i] + G[i, j]", 1), ("G[i, j] + D[i]", 0), ("max(D[i], G[i, j])", None)],
)
def test_semiring_translations_split_their_weights(update, weight):
    (candidate,) = _candidates(_relaxation(update)).values()
    assert candidate.weight == weight


def test_weights_whose_fill_is_not_the_zero_are_not_split():
    # 0.0 is not the zero of (min, +), so a dropped edge would be an edge of
    # weight 0.0.
    source = _relaxation("D[i] + G[i, j]").replace(
        "G: Tensor(Dense(Dense(Element(Inf))))", "G: Tensor(Dense(Dense(Element(0.0))))"
    )
    (candidate,) = _candidates(source).values()
    assert candidate.weight is None


@pytest.mark.parametrize(
    "update, has_precondition",
    [
        # x <= max(x, G) always holds.
        ("max(D[i], G[i, j])", False),
        # x <= x * G holds for every x only when G == 1.
        ("D[i] * G[i, j]", True),
        ("G[i, j] + D[i]", True),
    ],
)
def test_translations_which_are_candidates(update, has_precondition):
    (candidate,) = _candidates(_relaxation(update)).values()
    assert (candidate.precondition is not None) == has_precondition


@pytest.mark.parametrize(
    "update, extra",
    [
        # x <= min(x, G) fails for every G.
        ("min(D[i], G[i, j])", ""),
        # D appears twice in the translation.
        ("D[i] + D[i] * G[i, j]", ""),
        # The fixpoint loop holds more than the einsum.
        ("D[i] + G[i, j]", "D[i] = D[i] + 1.0"),
        # G is not loop invariant.
        ("D[i] + G[i, j]", "G[i, j] = G[i, j] + 1.0"),
    ],
)
def test_loops_which_are_not_candidates(update, extra):
    assert not _candidates(_relaxation(update, extra))


def test_while_loops_are_not_candidates():
    assert not _candidates(WHILE_RELAXATION)


X = Alias("X")
B = Access(Alias("B"), (Index("i"),))
C = Access(Alias("C"), (Index("i"),))
XS = Access(X, (Index("i"),))


def _op(op, *args):
    return PointwiseCall(Literal(op), args)


@pytest.mark.parametrize(
    "translation, extensive, expected",
    [
        (_op(ffuncs.add, XS, B), True, (True, _op(ffuncs.le, Literal(0), B))),
        (_op(ffuncs.add, XS, B), False, (True, _op(ffuncs.le, B, Literal(0)))),
        (_op(ffuncs.min, XS, B), False, (True, None)),
        (_op(ffuncs.max, XS, B), True, (True, None)),
        (_op(ffuncs.min, XS, B), True, (False, None)),
        # A precondition on several operands of B.
        (
            _op(ffuncs.add, XS, _op(ffuncs.mul, B, C)),
            True,
            (True, _op(ffuncs.le, Literal(0), _op(ffuncs.mul, B, C))),
        ),
        # An op z3 can't express.
        (_op(ffuncs.truediv, XS, B), True, (False, None)),
    ],
)
def test_translation_precondition(translation, extensive, expected):
    assert translation_precondition(translation, X, extensive) == expected


DELTA = Access(Alias("delta"), ())


@pytest.mark.parametrize(
    "translation, extensive, expected",
    [
        # x + delta <= x + B
        (_op(ffuncs.add, XS, B), True, _op(ffuncs.le, DELTA, B)),
        (_op(ffuncs.add, B, XS), True, _op(ffuncs.le, DELTA, B)),
        # x + B <= x - delta
        (
            _op(ffuncs.add, XS, B),
            False,
            _op(ffuncs.le, B, _op(ffuncs.mul, Literal(-1), DELTA)),
        ),
        # min(x, B) is x for every large enough B.
        (_op(ffuncs.min, XS, B), False, None),
        (_op(ffuncs.max, XS, B), True, None),
        (_op(ffuncs.mul, XS, B), True, None),
        # An op z3 can't express.
        (_op(ffuncs.truediv, XS, B), True, None),
    ],
)
def test_heavy_condition(translation, extensive, expected):
    assert heavy_condition(translation, X, DELTA, extensive) == expected
