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
