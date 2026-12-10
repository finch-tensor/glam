import pytest

from algo_utils import load_graph


@pytest.fixture(scope="session")
def karate():
    """Zachary's karate club: 34 nodes, undirected, connected."""
    return load_graph("Newman", "karate")


@pytest.fixture(scope="session")
def directed():
    """A Gnutella peer-to-peer snapshot: 6301 nodes, directed, with many
    strongly connected components and unreachable nodes."""
    return load_graph("SNAP", "p2p-Gnutella08")
