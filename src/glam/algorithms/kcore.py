# The k-core of a symmetric graph without self edges, as LAGraph_KCore
# (LAGraph experimental) computes it: nodes of degree less than k are peeled,
# each round lowering the degrees of their neighbours by the number of peeled
# neighbours, until no remaining node has degree less than k. decomp[i] is k
# for the nodes of the k-core and 0 elsewhere. As in LAGraph, nodes of degree 0
# are never in the core (LAGraph's degree vector omits them), so they get 0
# even when k is 0.
kcore_prgm = """
function kcore(G, k)
    nG0 = size(G, 0)
    degree = Tensor(nG0)
    remaining = Tensor(nG0)
    frontier = Tensor(nG0)
    delta = Tensor(nG0)
    decomp = Tensor(nG0)

    degree[i] += G[i, j]
    remaining[i] = degree[i] > 0
    frontier[i] = remaining[i] and (degree[i] < k[])
    frontier_count[] += frontier[i]
    while (frontier_count[] > 0)
        remaining[i] = remaining[i] and (not frontier[i])
        delta[j] += frontier[i] and G[i, j]
        degree[i] = where(remaining[i], degree[i] - delta[i], 0)
        frontier[i] = remaining[i] and (degree[i] < k[])
        frontier_count[] += frontier[i]
    end
    decomp[i] = where(remaining[i], k[], 0)
    return decomp
end

G: Tensor(Dense(SparseList(Element(false))))
k: Scalar(0)
degree: Tensor(Dense(Element(0)))
remaining: Tensor(Dense(Element(false))) | Tensor(SparseByteMap(Element(false)))
frontier: Tensor(SparseByteMap(Element(false))) | Tensor(Dense(Element(false)))
delta: Tensor(Dense(Element(0)))
decomp: Tensor(Dense(Element(0)))
frontier_count: Scalar(0)
nG0: Scalar(0)
"""

# The subgraph of the k-core, as LAGraph_KCore_Decompose (LAGraph experimental)
# computes it from a decomposition: the edges of G between two nodes whose
# decomp is at least k, each holding 1. decomp is that of kcore (or the core
# numbers of kcore_all). LAGraph's decomp stores only the nodes of the core, so
# a 0 here marks a node outside it even when k is 0.
kcore_decompose_prgm = """
function kcore_decompose(G, decomp, k)
    nG0 = size(G, 0)
    nG1 = size(G, 1)
    D = Tensor(nG0, nG1)
    D[i, j] = G[i, j] * ((decomp[i] >= k[]) and (decomp[i] > 0)) * ((decomp[j] >= k[]) and (decomp[j] > 0))
    return D
end

G: Tensor(Dense(SparseList(Element(0))))
decomp: Tensor(Dense(Element(0)))
k: Scalar(0)
D: Tensor(Dense(SparseList(Element(0))))
nG0: Scalar(0)
nG1: Scalar(0)
"""
