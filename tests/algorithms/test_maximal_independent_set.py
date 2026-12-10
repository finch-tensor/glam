import finch
import networkx as nx
import numpy as np

from algo_utils import csr, dense
from glam.algorithms.maximal_independent_set import maximal_independent_set_prgm
from glam.executor import GlamExecutor


def test_maximal_independent_set_is_maximal(karate):
    seed = np.random.default_rng(0).integers(1, 2**31, karate.shape[0], dtype=np.int64)
    iset = GlamExecutor(maximal_independent_set_prgm)(
        {"G": [csr(karate)], "seed": [finch.asarray(seed)]}
    )
    members = {int(v) for v in np.flatnonzero(dense(iset))}
    graph = nx.from_scipy_sparse_array(karate)
    # Independent: no edge joins two members. Maximal: every other node has a
    # neighbour in the set.
    assert graph.subgraph(members).number_of_edges() == 0
    assert nx.is_dominating_set(graph, members)
