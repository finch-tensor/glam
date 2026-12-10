import numpy as np
from scipy.sparse.csgraph import shortest_path

from algo_utils import csr_inf, dense, one_hot, weights
from glam.algorithms import multi_source_sssp_prgm
from glam.executor import GlamExecutor

# Three sources which reach nearly all of the graph and one which reaches
# only itself.
SOURCES = [0, 100, 2500, 5000]


def test_multi_source_sssp_matches_dijkstra(directed):
    G = weights(directed, seed=0)
    S = one_hot(SOURCES, G.shape[0])
    D = GlamExecutor(multi_source_sssp_prgm)({"G": [csr_inf(G)], "S": [S]})
    expected = shortest_path(G, method="D", directed=True, indices=SOURCES)
    np.testing.assert_allclose(dense(D), expected)
