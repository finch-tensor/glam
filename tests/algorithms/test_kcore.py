import networkx as nx
import numpy as np

from algo_utils import csr, dense
from glam.algorithms.kcore import kcore_prgm
from glam.executor import GlamExecutor
from glam.ir.formats import scalar

K = 3


def test_kcore_matches_networkx(karate):
    decomp = GlamExecutor(kcore_prgm)({"G": [csr(karate)], "k": [scalar(K)]})
    core = nx.k_core(nx.from_scipy_sparse_array(karate), K)
    expected = np.zeros(karate.shape[0], dtype=np.int64)
    expected[list(core)] = K
    np.testing.assert_array_equal(dense(decomp), expected)

