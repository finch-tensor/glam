import networkx as nx
import numpy as np

from algo_utils import csr, dense
from glam.algorithms import kcore_all_prgm
from glam.executor import GlamExecutor


def test_kcore_all_matches_networkx(karate):
    decomp = GlamExecutor(kcore_all_prgm)({"G": [csr(karate)]})
    reference = nx.core_number(nx.from_scipy_sparse_array(karate))
    expected = np.array([reference[v] for v in range(karate.shape[0])])
    np.testing.assert_array_equal(dense(decomp), expected)
