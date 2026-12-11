"""Graphs and tensor conversions shared by the algorithm correctness tests."""

import math
import tarfile
import urllib.request
from pathlib import Path

import finch
import numpy as np
import scipy.io
import scipy.sparse as sp
from finch.algebra import as_fill
from finch.compile_jl.interop import tensor_to_jl
from finch.compile_jl.julia import jl
from finch.compile_jl.runtime import JuliaOwnedTensor

CACHE = Path(__file__).parent / ".graph_cache"
SUITESPARSE = "https://sparse.tamu.edu/MM"


def load_graph(group: str, name: str) -> sp.csr_matrix:
    """The boolean adjacency matrix, without self edges, of the SuiteSparse
    graph group/name, downloaded into the cache on first use."""
    mtx = CACHE / name / f"{name}.mtx"
    if not mtx.exists():
        CACHE.mkdir(exist_ok=True)
        archive = CACHE / f"{name}.tar.gz"
        # The mirror refuses urllib's default user agent.
        request = urllib.request.Request(
            f"{SUITESPARSE}/{group}/{name}.tar.gz", headers={"User-Agent": "curl/8"}
        )
        with urllib.request.urlopen(request) as response:
            archive.write_bytes(response.read())
        with tarfile.open(archive) as tar:
            tar.extractall(CACHE, filter="data")
    mat = sp.csr_matrix(scipy.io.mmread(mtx)).astype(bool)
    mat.setdiag(False)
    mat.eliminate_zeros()
    mat.sort_indices()
    return mat


def weights(mat: sp.csr_matrix, seed: int) -> sp.csr_matrix:
    """mat with a weight drawn uniformly from [1, 10) on each edge."""
    rng = np.random.default_rng(seed)
    weighted = mat.astype(np.float64)
    weighted.data = rng.uniform(1.0, 10.0, weighted.nnz)
    return weighted


def _int64_indices(mat: sp.csr_matrix) -> sp.csr_matrix:
    mat = sp.csr_matrix(mat)
    mat.sort_indices()
    mat.indices = mat.indices.astype(np.int64)
    mat.indptr = mat.indptr.astype(np.int64)
    return mat


def csr(mat: sp.spmatrix) -> finch.FiberTensor:
    """A Dense(SparseList) tensor of the rows of mat."""
    return finch.FiberTensor.from_scipy_csr(_int64_indices(mat))


def csr_inf(mat: sp.spmatrix) -> JuliaOwnedTensor:
    """A Dense(SparseList(Element(Inf))) tensor of the stored entries of mat."""
    tns = finch.FiberTensor.from_scipy_csr(_int64_indices(mat))
    tns = tns.with_fill(as_fill(np.float64(math.inf)))
    return JuliaOwnedTensor(tns.ftype, tns.shape, lambda _: None, tensor_to_jl(tns), False)


def one_hot(sources: list[int], n: int) -> finch.FiberTensor:
    """A Dense(SparseList) tensor whose row k marks node sources[k]."""
    rows = np.arange(len(sources))
    mat = sp.csr_matrix(
        (np.ones(len(sources), dtype=bool), (rows, sources)), shape=(len(sources), n)
    )
    return csr(mat)


def dense(tns) -> np.ndarray:
    """tns as a numpy array, read through Julia, which converts sparse
    tensors that finch.to_numpy does not."""
    raw = getattr(tns, "raw_julia_obj", None)
    if raw is None:
        raw = tensor_to_jl(tns)
    # Julia orders the dimensions of the tensor in reverse.
    return np.asarray(jl.Array(raw)).T


def bfs_levels(hops: np.ndarray) -> np.ndarray:
    """BFS levels as glam numbers them: 1 at the source, 0 where unreached."""
    return np.where(np.isfinite(hops), hops + 1, 0).astype(np.int64)
