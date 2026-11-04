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
    k[] = 0

    while remaining_count[] > 0
        k[] = k[] + 1
        frontier[i] = degree[i] == k[]
        frontier_count[] += frontier[i]
        decomp[i] = where(remaining[i], k[], decomp[i])
        while frontier_count[] > 0
            remaining_count[] = remaining_count[] - frontier_count[]
            remaining[i] = remaining[i] and (not frontier[i])
            delta[j] += frontier[i] and G[i, j] and remaining[j]
            degree[i] = where(remaining[i], degree[i] - delta[i], 0)
            frontier[i] = remaining[i] and (degree[i] <= k[])
            frontier_count[] += frontier[i]
        end
    end

    return decomp
end

G: Tensor(Dense(SparseList(Element(false))))
degree: Tensor(Dense(Element(0)))
remaining: Tensor(Dense(Element(false))) | Tensor(SparseByteMap(Element(false)))
frontier: Tensor(SparseByteMap(Element(false))) | Tensor(Dense(Element(false)))
delta: Tensor(Dense(Element(0)))
decomp: Tensor(Dense(Element(0)))
remaining_count: Scalar(0)
frontier_count: Scalar(0)
k: Scalar(0)
"""
