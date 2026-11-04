# The core number of every node of the undirected graph G, as LAGraph_KCore_All
# finds them: for k = 1, 2, ..., nodes are removed while their degree is below
# k, and those removed at k have core number k - 1. Nodes with no edges have
# core number 0.
kcore_all_prgm = """
function kcore_all(G)
    degree = Tensor(size(G, 0))
    remaining = Tensor(size(G, 0))
    frontier = Tensor(size(G, 0))
    delta = Tensor(size(G, 0))
    decomp = Tensor(size(G, 0))
    degree[i] += G[i, j]
    remaining[i] = degree[i] > 0
    remaining_count[] += remaining[i]
    k[] = 1
    while remaining_count[] > 0
        frontier[i] = remaining[i] and (degree[i] < k[])
        frontier_count[] += frontier[i]
        while frontier_count[] > 0
            decomp[i] = where(frontier[i], k[] - 1, decomp[i])
            remaining[i] = remaining[i] and (not frontier[i])
            delta[j] += frontier[i] and G[i, j]
            degree[i] = where(remaining[i], degree[i] - delta[i], 0)
            frontier[i] = remaining[i] and (degree[i] < k[])
            frontier_count[] += frontier[i]
        end
        k[] = k[] + 1
        remaining_count[] += remaining[i]
    end
    return decomp
end

G: Tensor(Dense(SparseList(Element(false))))
degree: Tensor(Dense(Element(0)))
remaining: Tensor(Dense(Element(false)))
frontier: Tensor(SparseByteMap(Element(false)))
delta: Tensor(Dense(Element(0)))
decomp: Tensor(Dense(Element(0)))
remaining_count: Scalar(0)
frontier_count: Scalar(0)
k: Scalar(0)
"""
