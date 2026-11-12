betweenness_prgm = """
function betweenness(G, S)
    nS0 = size(S, 0)
    nG0 = size(G, 0)
    frontier = Tensor(nS0[], nG0[])
    paths = Tensor(nS0[], nG0[])
    H = Tensor(nG0[], nS0[], nG0[])
    unvisited = Tensor(nS0[], nG0[])
    bc_update = Tensor(nS0[], nG0[])
    W = Tensor(nS0[], nG0[])
    upd = Tensor(nS0[], nG0[])
    centrality = Tensor(nG0[])

    frontier[k, j] = where(S[k, j], 1.0, 0.0)
    paths[k, i] = 0.0
    unvisited[k, i] = true
    d[] = 0
    nonempty[] = true
    while (nonempty[])
        d[] = d[] + 1
        paths[k, i] = paths[k, i] + frontier[k, i]
        H[d[] - 1, k, i] = frontier[k, i] > 0.0
        unvisited[k, i] = unvisited[k, i] and (frontier[k, i] == 0.0)
        frontier[k, j] += frontier[k, i] * G[i, j] * unvisited[k, j]
        nonempty[] or= frontier[k, i] > 0.0
    end

    bc_update[k, i] = 1.0
    while (d[] > 2)
        W[k, j] = where(H[d[] - 1, k, j], bc_update[k, j] / paths[k, j], 0.0)
        upd[k, i] += where(H[d[] - 2, k, i], G[i, j] * W[k, j], 0.0)
        bc_update[k, i] = bc_update[k, i] + upd[k, i] * paths[k, i]
        d[] = d[] - 1
    end
    centrality[i] += bc_update[k, i]
    centrality[i] = centrality[i] - nS0[]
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
nonempty: Scalar(false)
nS0: Scalar(0)
nG0: Scalar(0)
"""
