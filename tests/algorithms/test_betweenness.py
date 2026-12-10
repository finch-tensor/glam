import networkx as nx
import numpy as np

from algo_utils import csr, dense, one_hot
from glam.algorithms.betweenness import betweenness_prgm
from glam.executor import GlamExecutor

SOURCES = [0, 5, 16, 33]


def test_betweenness_matches_networkx(karate):
    S = one_hot(SOURCES, karate.shape[0])
    centrality = GlamExecutor(betweenness_prgm)({"G": [csr(karate)], "S": [S]})
    graph = nx.from_scipy_sparse_array(karate, create_using=nx.DiGraph)
    reference = nx.betweenness_centrality_subset(
        graph, sources=SOURCES, targets=list(graph), normalized=False
    )
    expected = np.array([reference[v] for v in range(karate.shape[0])])
    np.testing.assert_allclose(dense(centrality), expected)
