import numpy as np
from scipy.sparse.csgraph import shortest_path

from algo_utils import bfs_levels, csr, dense, one_hot
from glam.algorithms import multi_source_bfs_prgm
from glam.executor import GlamExecutor

# Three sources which reach nearly all of the graph and one which reaches
# only itself.
SOURCES = [0, 100, 2500, 5000]


def test_multi_source_bfs_matches_scipy(directed):
    S = one_hot(SOURCES, directed.shape[0])
    level = GlamExecutor(multi_source_bfs_prgm)({"G": [csr(directed)], "S": [S]})
    hops = shortest_path(directed, directed=True, unweighted=True, indices=SOURCES)
    np.testing.assert_array_equal(dense(level), bfs_levels(hops))
