import numpy as np
from scipy.sparse.csgraph import shortest_path

from algo_utils import bfs_levels, csr, dense
from glam.algorithms import bfs_prgm
from glam.executor import GlamExecutor
from glam.ir.formats import scalar


def test_bfs_matches_scipy(directed):
    level = GlamExecutor(bfs_prgm)({"G": [csr(directed)], "source": [scalar(0)]})
    hops = shortest_path(directed, directed=True, unweighted=True, indices=0)
    np.testing.assert_array_equal(dense(level), bfs_levels(hops))
