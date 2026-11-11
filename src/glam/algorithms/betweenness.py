betweenness_prgm = """
function betweenness(G, S)
    frontier = Tensor(size(S, 0), size(G, 0))
    paths = Tensor(size(S, 0), size(G, 0))
    H = Tensor(size(G, 0), size(S, 0), size(G, 0))
    unvisited = Tensor(size(S, 0), size(G, 0))
    bc_update = Tensor(size(S, 0), size(G, 0))
    W = Tensor(size(S, 0), size(G, 0))
    upd = Tensor(size(S, 0), size(G, 0))
    centrality = Tensor(size(G, 0))

    frontier[k, j] = where(S[k, j], 1.0, 0.0)
    paths[k, i] = 0.0
    unvisited[k, i] = true
    d[] = 0
    nonempty[] = true
    while nonempty[]
        d[] = d[] + 1
        paths[k, i] = paths[k, i] + frontier[k, i]
        H[d[] - 1, k, i] = frontier[k, i] > 0.0
        unvisited[k, i] = unvisited[k, i] and (frontier[k, i] == 0.0)
        frontier[k, j] += frontier[k, i] * G[i, j] * unvisited[k, j]
        nonempty[] or= frontier[k, i] > 0.0
    end

    bc_update[k, i] = 1.0
    W[k, j] = where(H[d[] - 1, k, j], bc_update[k, j] / paths[k, j], 0.0)
    while d[] > 2
        upd[k, i] += G[i, j] * W[k, j]
        bc_update[k, i] = bc_update[k, i] + where(H[d[] - 2, k, i], upd[k, i] * paths[k, i], 0.0)
        W[k, j] = where(H[d[] - 2, k, j], bc_update[k, j] / paths[k, j], 0.0)
        d[] = d[] - 1
    end
    ns[] = size(S, 0)
    centrality[i] += bc_update[k, i]
    centrality[i] = centrality[i] - ns[]
    return centrality
end

G: Tensor(Dense(SparseList(Element(false))))
S: Tensor(Dense(SparseList(Element(false))))
frontier: Tensor(Dense(SparseByteMap(Element(0.0)))) | Tensor(Dense(Dense(Element(0.0))))
paths: Tensor(Dense(Dense(Element(0.0))))
H: Tensor(SparseHash(Dense(SparseList(Element(false)))))
unvisited: Tensor(Dense(Dense(Element(false)))) | Tensor(Dense(SparseByteMap(Element(false))))
bc_update: Tensor(Dense(Dense(Element(0.0))))
W: Tensor(Dense(SparseByteMap(Element(0.0)))) | Tensor(Dense(Dense(Element(0.0))))
upd: Tensor(Dense(SparseByteMap(Element(0.0)))) | Tensor(Dense(Dense(Element(0.0))))
centrality: Tensor(Dense(Element(0.0)))
d: Scalar(0)
ns: Scalar(0)
nonempty: Scalar(false)
"""
