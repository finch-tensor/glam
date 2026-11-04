# The k-core of the undirected graph G, as LAGraph_KCore finds it: nodes are
# removed while their degree is below k, and nodes with no edges are never in
# it. decomp is k for the nodes of the k-core and -1, its fill, for the others,
# so the k-core is its stored entries even for k = 0.
kcore_prgm = """
function kcore(G, k)
    degree = Tensor(size(G, 0))
    remaining = Tensor(size(G, 0))
    frontier = Tensor(size(G, 0))
    delta = Tensor(size(G, 0))
    decomp = Tensor(size(G, 0))
    degree[i] += G[i, j]
    remaining[i] = degree[i] > 0
    frontier[i] = remaining[i] and (degree[i] < k[])
    frontier_count[] += frontier[i]
    while frontier_count[] > 0
        remaining[i] = remaining[i] and (not frontier[i])
        delta[j] += frontier[i] and G[i, j]
        degree[i] = where(remaining[i], degree[i] - delta[i], 0)
        frontier[i] = remaining[i] and (degree[i] < k[])
        frontier_count[] += frontier[i]
    end
    decomp[i] = where(remaining[i], k[], -1)
    return decomp
end

G: Tensor(Dense(SparseList(Element(false))))
k: Scalar(0)
degree: Tensor(Dense(Element(0)))
remaining: Tensor(Dense(Element(false)))
frontier: Tensor(SparseByteMap(Element(false)))
delta: Tensor(Dense(Element(0)))
decomp: Tensor(SparseList(Element(-1)))
frontier_count: Scalar(0)
"""
