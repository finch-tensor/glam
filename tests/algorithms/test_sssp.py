import numpy as np
from scipy.sparse.csgraph import shortest_path

from algo_utils import csr_inf, dense, weights
from glam.algorithms import sssp_prgm
from glam.executor import GlamExecutor
from glam.ir.formats import scalar


def test_sssp_matches_dijkstra(directed):
    G = weights(directed, seed=0)
    D = GlamExecutor(sssp_prgm)({"G": [csr_inf(G)], "source": [scalar(0)]})
    expected = shortest_path(G, method="D", directed=True, indices=0)
    np.testing.assert_allclose(dense(D), expected)
