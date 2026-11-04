kcore_all_prgm = """
function kcore_all(G)
    degree = Tensor(size(G, 0))
    done = Tensor(size(G, 0))
    frontier = Tensor(size(G, 0))
    delta = Tensor(size(G, 0))
    decomp = Tensor(size(G, 0))

    degree[i] += G[i, j]
    done[i] = degree[i] == 0
    todo[] += degree[i] > 0
    k[] = 0

    while todo[] > 0
        k[] = k[] + 1
        frontier[i] = degree[i] == k[]
        frontier_count[] += frontier[i]
        decomp[i] = where(degree[i] != 0, k[], decomp[i])
        while frontier_count[] > 0
            todo[] = todo[] - frontier_count[]
            done[i] = done[i] or frontier[i]
            delta[j] += frontier[i] and G[i, j]
            degree[i] = where(done[i], 0, degree[i] - delta[i])
            frontier[i] = (not done[i]) and (degree[i] <= k[])
            frontier_count[] += frontier[i]
        end
    end

    return decomp
end

G: Tensor(Dense(SparseList(Element(false))))
degree: Tensor(Dense(Element(0))) | Tensor(SparseList(Element(0)))
done: Tensor(Dense(Element(false)))
frontier: Tensor(SparseByteMap(Element(false))) | Tensor(Dense(Element(false)))
delta: Tensor(Dense(Element(0))) | Tensor(SparseByteMap(Element(0)))
decomp: Tensor(Dense(Element(0)))
todo: Scalar(0)
frontier_count: Scalar(0)
k: Scalar(0)
"""
