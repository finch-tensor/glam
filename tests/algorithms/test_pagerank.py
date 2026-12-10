import networkx as nx
import numpy as np

from algo_utils import csr, dense
from glam.algorithms import pagerank_prgm
from glam.executor import GlamExecutor
from glam.ir.formats import scalar

DAMPING = 0.85


# The karate graph has no dangling nodes, on which GAP PageRank, which does not
# redistribute their rank, would differ from networkx.
def test_pagerank_matches_networkx(karate):
    rank = GlamExecutor(pagerank_prgm)(
        {
            "G": [csr(karate)],
            "damping": [scalar(DAMPING)],
            "tolerance": [scalar(1e-12)],
            "max_iter": [scalar(1000)],
        }
    )
    reference = nx.pagerank(nx.from_scipy_sparse_array(karate), alpha=DAMPING, tol=1e-14)
    expected = np.array([reference[v] for v in range(karate.shape[0])])
    np.testing.assert_allclose(dense(rank), expected, rtol=1e-6)
