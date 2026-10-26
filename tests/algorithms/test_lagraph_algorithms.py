"""The GLAM ports of LAGraph algorithms that apply min and max semirings in
loops, run without optimizations and checked against references that apply
the same deterministic rules."""

import math
from pathlib import Path

import finch
import numpy as np
import pytest
import scipy.sparse as sp
from finch.compile_jl.interop import tensor_to_jl
from finch.compile_jl.julia import jl
from finch.compile_jl.runtime import JuliaOwnedTensor
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree

from glam.algorithms import (
    cdlp_prgm,
    coloring_prgm,
    fastsv_prgm,
    maximal_matching_prgm,
    mis_prgm,
    msf_prgm,
    peer_pressure_prgm,
    scc_prgm,
)
from glam.executor import GlamExecutor
from glam.ir.formats import fiber_ftype, scalar

SEEDS = (0, 1, 2)


def _executor(program):
    """A module scoped fixture compiling program once for each backend."""

    @pytest.fixture(scope="module", params=(True, False), ids=("interpreter", "julia_module"))
    def fixture(request):
        return GlamExecutor(program, optimize="", use_interpreter=request.param)

    return fixture


def _csr(dense, dtype=None):
    """A Dense(SparseList) tensor of the nonzeros of dense."""
    mat = sp.csr_matrix(dense if dtype is None else np.asarray(dense, dtype=dtype))
    mat.sort_indices()
    mat.indices = mat.indices.astype(np.int64)
    mat.indptr = mat.indptr.astype(np.int64)
    return finch.FiberTensor.from_scipy_csr(mat)


def _csr_inf(dense):
    """A Dense(SparseList(Element(Inf))) tensor of the finite entries of dense."""
    rows, cols = np.nonzero(np.isfinite(dense))
    mat = sp.csr_matrix((dense[rows, cols], (rows, cols)), shape=dense.shape)
    tns = _csr(mat)
    tns.lvl.lvl.lvl._format = tns.lvl.lvl.lvl._format.with_fill(np.float64(math.inf))
    return JuliaOwnedTensor(tns.ftype, tns.shape, lambda _: None, tensor_to_jl(tns), False)


def _vector(values, fill):
    values = np.asarray(values)
    return fiber_ftype(("Dense",), values.dtype.type(fill)).from_numpy(values)


def _dense(tns):
    """tns as a numpy array, read through Julia."""
    raw = getattr(tns, "raw_julia_obj", None)
    if raw is None:
        raw = tensor_to_jl(tns)
    return np.asarray(jl.Array(raw)).T


def _undirected(n, p, seed, isolated=()):
    """A random symmetric boolean adjacency matrix without self edges."""
    rng = np.random.default_rng(seed)
    adj = np.triu(rng.random((n, n)) < p, 1)
    adj = adj | adj.T
    for v in isolated:
        adj[v] = adj[:, v] = False
    return adj


def _directed(n, p, seed):
    rng = np.random.default_rng(seed)
    adj = rng.random((n, n)) < p
    np.fill_diagonal(adj, False)
    return adj


def _least_member(labels):
    """Each vertex labeled with the least vertex of its label's class."""
    least = {}
    for v, label in enumerate(labels):
        least.setdefault(label, v)
    return np.array([least[label] for label in labels])


# --- LG_CC_FastSV7 ----------------------------------------------------------

fastsv = _executor(fastsv_prgm)


@pytest.mark.parametrize("seed", SEEDS)
def test_fastsv_labels_components_by_their_least_vertex(fastsv, seed):
    adj = _undirected(24, 0.07, seed, isolated=(5,))
    labels = _dense(fastsv({"G": [_csr(adj, bool)]}))
    _, expected = connected_components(adj, directed=False)
    np.testing.assert_array_equal(labels, _least_member(expected))


# --- LAGraph_scc ------------------------------------------------------------

scc = _executor(scc_prgm)


@pytest.mark.parametrize("seed", SEEDS)
def test_scc_labels_strong_components_by_their_least_vertex(scc, seed):
    adj = _directed(24, 0.08, seed)
    labels = _dense(scc({"G": [_csr(adj, bool)]}))
    _, expected = connected_components(adj, directed=True, connection="strong")
    np.testing.assert_array_equal(labels, _least_member(expected))


LAGRAPH_DATA = Path(__file__).parents[3] / "GlamBenchmarks/deps/LAGraph/data"


@pytest.mark.skipif(not (LAGRAPH_DATA / "cover.mtx").exists(), reason="no LAGraph data")
def test_scc_matches_lagraph_on_cover(scc):
    import scipy.io

    adj = scipy.io.mmread(str(LAGRAPH_DATA / "cover.mtx")).toarray() != 0
    labels = _dense(scc({"G": [_csr(adj, bool)]}))
    # The expected components of experimental/test/test_scc.c.
    assert labels.tolist() == [0, 0, 2, 0, 4, 2, 0]


# --- LAGraph_msf ------------------------------------------------------------

msf = _executor(msf_prgm)


@pytest.mark.parametrize("seed", SEEDS)
def test_msf_matches_scipy_minimum_spanning_tree(msf, seed):
    n = 24
    rng = np.random.default_rng(seed)
    upper = np.triu(rng.random((n, n)) < 0.15, 1)
    # Distinct weights, so the minimum spanning forest is unique.
    weights = np.where(upper, rng.random((n, n)) + 1.0, 0.0)
    weights = weights + weights.T
    forest, roots = msf({"A": [_csr_inf(np.where(weights > 0, weights, np.inf))]})

    forest = _dense(forest)
    forest = np.where(np.isfinite(forest), forest, 0.0)
    expected = minimum_spanning_tree(sp.csr_matrix(weights)).toarray()
    # forest stores each edge once, in either orientation.
    edges = (forest != 0) | (forest.T != 0)
    np.testing.assert_array_equal(edges, (expected != 0) | (expected.T != 0))
    assert forest.sum() == pytest.approx(expected.sum())

    _, components = connected_components(weights != 0, directed=False)
    roots = _dense(roots)
    assert all(
        (roots[i] == roots[j]) == (components[i] == components[j])
        for i in range(n)
        for j in range(n)
    )


# --- LAGraph_MaximalMatching ------------------------------------------------

maximal_matching = _executor(maximal_matching_prgm)


def _incidence(adj):
    """The node x edge incidence matrix of the undirected graph adj."""
    us, vs = np.nonzero(np.triu(adj, 1))
    inc = np.zeros((len(adj), len(us)))
    inc[us, np.arange(len(us))] = 1.0
    inc[vs, np.arange(len(us))] = 1.0
    return inc


def _matching_reference(inc, scores):
    inc = inc != 0
    degree = (inc * inc.sum(1)[:, None]).sum(0)
    candidates = np.ones(inc.shape[1], bool)
    matching = np.zeros_like(candidates)
    stalled = False
    while candidates.any():
        before = candidates.sum()
        score = np.where(candidates, scores if stalled else scores / degree, -np.inf)
        node_max = np.array([score[row].max(initial=-np.inf) for row in inc])
        edge_max = np.array([node_max[col].max() for col in inc.T])
        new = candidates & (score >= edge_max)
        matching |= new
        nodes = (inc & new).any(1)
        candidates &= ~(inc & nodes[:, None]).any(0)
        stalled = candidates.sum() == before
    return matching


@pytest.mark.parametrize("seed", SEEDS)
def test_maximal_matching_is_a_maximal_matching(maximal_matching, seed):
    adj = _undirected(24, 0.15, seed, isolated=(3,))
    inc = _incidence(adj)
    scores = np.random.default_rng(100 + seed).random(inc.shape[1])
    matching = _dense(maximal_matching({"E": [_csr(inc)], "R": [_vector(scores, 0.0)]}))
    matching = matching.astype(bool)

    np.testing.assert_array_equal(matching, _matching_reference(inc, scores))
    # The checks of experimental/test/test_MaximalMatching.c: no node has two
    # matched edges, and every edge touches a matched node.
    matched_nodes = (inc[:, matching] != 0).sum(1)
    assert matched_nodes.max() <= 1
    assert ((inc != 0) & (matched_nodes[:, None] > 0)).any(0).all()


# --- LAGraph_MaximalIndependentSet ------------------------------------------

mis = _executor(mis_prgm)


def _mis_reference(adj, scores):
    degree = adj.sum(1)
    iset = degree == 0
    candidates = degree > 0
    stalled = False
    while candidates.any():
        before = candidates.sum()
        score = np.where(candidates, scores if stalled else scores / np.maximum(degree, 1), -np.inf)
        neighbor_max = np.array([score[row].max(initial=-np.inf) for row in adj])
        new = candidates & (score > neighbor_max)
        iset |= new
        candidates &= ~(new | (adj & new).any(1))
        stalled = candidates.sum() == before
    return iset


@pytest.mark.parametrize("seed", SEEDS)
def test_mis_is_a_maximal_independent_set(mis, seed):
    adj = _undirected(24, 0.15, seed, isolated=(3,))
    scores = np.random.default_rng(100 + seed).random(len(adj))
    iset = _dense(mis({"G": [_csr(adj, bool)], "R": [_vector(scores, 0.0)]})).astype(bool)

    np.testing.assert_array_equal(iset, _mis_reference(adj, scores))
    # The checks of src/test/LG_check_mis.c.
    assert not adj[np.ix_(iset, iset)].any()
    assert (iset | (adj & iset).any(1)).all()


def test_mis_breaks_ties_of_scaled_scores(mis):
    # A path whose scores scaled by degree, [2, 2, 3, 3], tie between
    # neighbors, so the first round adds nothing and the next uses R.
    adj = np.zeros((4, 4), bool)
    for u in range(3):
        adj[u, u + 1] = adj[u + 1, u] = True
    scores = np.array([2.0, 4.0, 6.0, 3.0])
    iset = _dense(mis({"G": [_csr(adj, bool)], "R": [_vector(scores, 0.0)]})).astype(bool)
    np.testing.assert_array_equal(iset, [True, False, True, False])


# --- LAGraph_coloring_independent_set ---------------------------------------

coloring = _executor(coloring_prgm)


def _coloring_reference(adj, weights):
    weights = weights.copy()
    color = np.zeros(len(adj), int)
    c = 1
    while True:
        stored = weights > 0
        max_weight = np.array([weights[row & stored].max(initial=-np.inf) for row in adj])
        new = (color == 0) & (weights > max_weight)
        if not new.any():
            return color, c - 1
        color[new] = c
        weights[new] = 0
        c += 1


@pytest.mark.parametrize("seed", SEEDS)
def test_coloring_is_a_proper_coloring(coloring, seed):
    adj = _undirected(24, 0.2, seed)
    weights = np.random.default_rng(100 + seed).permutation(len(adj)) + 1.0
    color, num_colors = coloring({"G": [_csr(adj, bool)], "W": [_vector(weights, 0.0)]})
    color = _dense(color)

    expected, expected_num = _coloring_reference(adj, weights)
    np.testing.assert_array_equal(color, expected)
    assert num_colors.item() == expected_num == color.max()
    # The checks of src/test/LG_check_coloring.c.
    assert (color > 0).all()
    us, vs = np.nonzero(adj)
    assert (color[us] != color[vs]).all()


# --- LAGr_PeerPressureClustering --------------------------------------------

peer_pressure = _executor(peer_pressure_prgm)


def _peer_pressure_reference(A, normalize, make_undirected, thresh, max_iter):
    n = len(A)
    S = A.copy()
    if make_undirected:
        S = np.where((A != 0) & (A.T != 0), 1.0, A + A.T)
    np.fill_diagonal(S, 1.0)
    if normalize:
        S = S / S.sum(1)[:, None]
    labels = np.arange(n)
    it = 0
    while True:
        C = labels[None, :] == np.arange(n)[:, None]
        # argmax takes the least cluster among those of most votes.
        new = (C @ S).argmax(0)
        moved = (n - (labels == new).sum()) / n
        labels = new
        if moved <= thresh or it > max_iter:
            return labels
        it += 1


@pytest.mark.parametrize(
    "seed, normalize, make_undirected",
    ((0, True, False), (1, False, True), (2, False, False), (3, True, True)),
)
def test_peer_pressure_matches_reference(peer_pressure, seed, normalize, make_undirected):
    rng = np.random.default_rng(seed)
    # Integer weights, so the sums of votes compare exactly.
    A = (rng.random((20, 20)) < 0.15) * rng.integers(1, 4, (20, 20)).astype(float)
    np.fill_diagonal(A, 0.0)
    labels = peer_pressure(
        {
            "A": [_csr(A)],
            "normalize": [scalar(normalize)],
            "make_undirected": [scalar(make_undirected)],
            "thresh": [scalar(1e-4)],
            "max_iter": [scalar(50)],
        }
    )
    expected = _peer_pressure_reference(A, normalize, make_undirected, 1e-4, 50)
    np.testing.assert_array_equal(_dense(labels), expected)


# --- LAGraph_cdlp_withsort --------------------------------------------------

cdlp = _executor(cdlp_prgm)


def _cdlp_reference(adj, itermax):
    labels = np.arange(len(adj))
    for _ in range(itermax):
        new = labels.copy()
        for v in range(len(adj)):
            neighbors = np.concatenate([labels[adj[v]], labels[adj[:, v]]])
            if len(neighbors):
                values, counts = np.unique(neighbors, return_counts=True)
                new[v] = values[counts == counts.max()].min()
        if np.array_equal(new, labels):
            break
        labels = new
    return labels


@pytest.mark.parametrize("directed", (False, True))
@pytest.mark.parametrize("seed", SEEDS)
def test_cdlp_takes_the_most_frequent_neighbor_label(cdlp, seed, directed):
    adj = _directed(20, 0.12, seed) if directed else _undirected(20, 0.15, seed, isolated=(4,))
    labels = cdlp({"G": [_csr(adj, bool)], "itermax": [scalar(100)]})
    np.testing.assert_array_equal(_dense(labels), _cdlp_reference(adj, 100))
