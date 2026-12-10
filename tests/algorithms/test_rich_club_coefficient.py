import networkx as nx
import numpy as np

from algo_utils import csr, dense
from glam.algorithms.rich_club_coefficient import rich_club_coefficient_prgm
from glam.executor import GlamExecutor


def test_rich_club_coefficient_matches_networkx(karate):
    rcc = dense(GlamExecutor(rich_club_coefficient_prgm)({"G": [csr(karate)]}))
    reference = nx.rich_club_coefficient(nx.from_scipy_sparse_array(karate), normalized=False)
    maxdeg = int(karate.sum(axis=1).max())
    # networkx stops at k = maxdeg - 2. At k = maxdeg - 1 at most one node has
    # degree above k, so the coefficient is 0.
    expected = np.array([reference[k] for k in range(maxdeg - 1)] + [0.0])
    np.testing.assert_allclose(rcc, expected)
