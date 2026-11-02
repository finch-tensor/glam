import math

import finch
import numpy as np
import pytest
import scipy.sparse as sp
from finch.compile_jl.interop import tensor_to_jl
from finch.compile_jl.julia import jl
from finch.compile_jl.runtime import JuliaOwnedTensor
from scipy.sparse.csgraph import shortest_path

from glam.executor import NORMALIZATION_PIPELINE, GlamExecutor
from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import IfElse
from glam.ir.formats import fiber_ftype, scalar
from glam.passes.core_analyze.delta_stepping_analysis import DeltaSteppingAnalysisPass
from glam.passes.passes import GlamPassContext, run_pipeline

SSSP_BASIC = """
function sssp_basic(G, source)
    D = Tensor(size(G, 0))
    D_new = Tensor(size(G, 0))
    D[i] = Inf
    D[source[]] = 0.0
    t[] = 0
    while t[] < size(G, 0)
        D_new[j] min= D[i] + G[i, j]
        D[i] = min(D_new[i], D[i])
        t[] = t[] + 1
    end
    return D
end

G: Tensor(Dense(SparseList(Element(Inf))))
source: Scalar(0)
t: Scalar(0)
D: Tensor(Dense(Element(Inf)))
D_new: Tensor(Dense(Element(Inf)))
"""

WIDEST_PATH = """
function widest(G, source)
    W = Tensor(size(G, 0))
    W_new = Tensor(size(G, 0))
    W[i] = 0.0
    W[source[]] = 10.0
    t[] = 0
    while t[] < size(G, 0)
        W_new[j] max= min(W[i], G[i, j])
        W[i] = max(W_new[i], W[i])
        t[] = t[] + 1
    end
    return W
end

G: Tensor(Dense(Dense(Element(0.0))))
source: Scalar(0)
t: Scalar(0)
W: Tensor(Dense(Element(0.0)))
W_new: Tensor(Dense(Element(-Inf)))
"""


def _relaxation(update: str, extra: str = "") -> str:
    """A loop relaxing D with update, followed by the statements extra."""
    return f"""
function f(G, source)
    D = Tensor(size(G, 0))
    D_new = Tensor(size(G, 0))
    D[i] = Inf
    D[source[]] = 0.0
    t[] = 0
    while t[] < size(G, 0)
        D_new[j] min= {update}
        D[i] = min(D_new[i], D[i])
        {extra}
        t[] = t[] + 1
    end
    return D
end

G: Tensor(Dense(Dense(Element(Inf))))
source: Scalar(0)
t: Scalar(0)
D: Tensor(Dense(Element(Inf)))
D_new: Tensor(Dense(Element(Inf)))
"""


def _csr_inf(dense):
    """A Dense(SparseList(Element(Inf))) tensor of the finite entries of dense."""
    rows, cols = np.nonzero(np.isfinite(dense))
    mat = sp.csr_matrix((dense[rows, cols], (rows, cols)), shape=dense.shape)
    mat.sort_indices()
    mat.indices = mat.indices.astype(np.int64)
    mat.indptr = mat.indptr.astype(np.int64)
    tns = finch.FiberTensor.from_scipy_csr(mat)
    tns.lvl.lvl.lvl._format = tns.lvl.lvl.lvl._format.with_fill(np.float64(math.inf))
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
    pipeline = (*NORMALIZATION_PIPELINE, DeltaSteppingAnalysisPass())
    run_pipeline(pipeline, function, context)
    return context.get_result(DeltaSteppingAnalysisPass)


def _weights(n: int, p: float, seed: int, negative: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    weights = np.where(rng.random((n, n)) < p, rng.uniform(0.1, 5.0, (n, n)), math.inf)
    np.fill_diagonal(weights, math.inf)
    if negative:
        # A DAG, so the negative weights make no negative cycles.
        weights = np.where(np.triu(np.ones((n, n)), 1) > 0, weights - 1.0, math.inf)
    return weights


@pytest.mark.parametrize("use_interpreter", (True, False), ids=("interpreter", "julia_module"))
def test_sssp_basic_is_rewritten_and_matches(use_interpreter):
    base = GlamExecutor(SSSP_BASIC, optimize="", use_interpreter=use_interpreter)
    delta = GlamExecutor(SSSP_BASIC, optimize="delta-step", use_interpreter=use_interpreter)
    # The rewrite runs behind a guard that the weights are non-negative.
    assert any(isinstance(s, IfElse) for s in delta.core_program.body.bodies)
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


def test_widest_path_walks_buckets_downwards():
    base = GlamExecutor(WIDEST_PATH, optimize="")
    delta = GlamExecutor(WIDEST_PATH, optimize="delta-step")
    # min is monotonic without a condition, so there is no guard.
    assert not any(isinstance(s, IfElse) for s in delta.core_program.body.bodies)
    assert "sub(#start" in str(delta.core_program)
    for seed in range(3):
        rng = np.random.default_rng(seed)
        widths = np.where(rng.random((25, 25)) < 0.2, rng.uniform(0.5, 9.0, (25, 25)), 0.0)
        graph = fiber_ftype(("Dense", "Dense"), np.float64(0.0)).from_numpy
        expected = _dense(base({"G": [graph(widths)], "source": [scalar(0)]}))
        actual = _dense(delta({"G": [graph(widths)], "source": [scalar(0)]}))
        np.testing.assert_allclose(actual, expected)


def test_relaxation_is_a_candidate():
    assert len(_candidates(_relaxation("D[i] + G[i, j]"))) == 1


@pytest.mark.parametrize(
    "update, extra",
    [
        # min and * are not monotonic in opposite directions.
        ("D[i] * G[i, j]", ""),
        # D is written by more than the fold.
        ("D[i] + G[i, j]", "D[i] = D[i] + 1.0"),
        # G is not loop invariant.
        ("D[i] + G[i, j]", "G[i, j] = G[i, j] + 1.0"),
    ],
)
def test_loops_which_are_not_candidates(update, extra):
    assert not _candidates(_relaxation(update, extra))

