import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from algo_utils import csr, dense
from glam.algorithms.connected_components import connected_components_prgm
from glam.executor import GlamExecutor


def _sparsified(mat: sp.csr_matrix, keep: float, seed: int) -> sp.csr_matrix:
    """The undirected graph of a random fraction keep of the edges of mat,
    which splits it into many components."""
    upper = sp.triu((mat + mat.T).astype(bool), 1).tocoo()
    kept = np.random.default_rng(seed).random(upper.nnz) < keep
    half = sp.coo_matrix(
        (np.ones(kept.sum(), dtype=bool), (upper.row[kept], upper.col[kept])),
        shape=mat.shape,
    )
    return (half + half.T).tocsr()


def test_connected_components_labels_by_least_node(directed):
    G = _sparsified(directed, keep=0.3, seed=0)
    labels = GlamExecutor(connected_components_prgm)({"G": [csr(G)]})
    _, component = connected_components(G, directed=False)
    # Every node is labelled by the least node of its component.
    least = np.full(component.max() + 1, G.shape[0])
    np.minimum.at(least, component, np.arange(G.shape[0]))
    np.testing.assert_array_equal(dense(labels), least[component])
