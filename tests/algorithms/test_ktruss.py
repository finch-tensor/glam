import networkx as nx
import numpy as np

from algo_utils import csr, dense
from glam.algorithms.ktruss import ktruss_prgm
from glam.executor import GlamExecutor
from glam.ir.formats import scalar

K = 4


def test_ktruss_matches_networkx(karate):
    S = GlamExecutor(ktruss_prgm)({"G": [csr(karate)], "k": [scalar(K)]})
    truss = nx.k_truss(nx.from_scipy_sparse_array(karate), K)
    n = karate.shape[0]
    A = np.zeros((n, n), dtype=np.int64)
    for u, v in truss.edges:
        A[u, v] = A[v, u] = 1
    np.testing.assert_array_equal(dense(S) != 0, A)
