import numpy as np
from scipy.sparse.csgraph import connected_components

from algo_utils import csr, dense
from glam.algorithms import scc_prgm
from glam.executor import GlamExecutor


def test_scc_matches_scipy(directed):
    labels = dense(GlamExecutor(scc_prgm)({"G": [csr(directed)]}))
    _, expected = connected_components(directed, directed=True, connection="strong")
    # The labels name the same components when each label of one pairs with
    # exactly one label of the other.
    pairs = np.unique(np.stack([labels, expected]), axis=1)
    assert pairs.shape[1] == len(np.unique(labels)) == len(np.unique(expected))
