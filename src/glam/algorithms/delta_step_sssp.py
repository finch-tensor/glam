sssp_basic = """
function sssp_basic(G, source)
    D = Tensor(size(G, 0))
    D_new = Tensor(size(G, 0))
    
    D[i] = Inf
    D[source[]] = 0.0
    t[] = 0
    while t[] < size(G, 0)
        D_new[j] min= D[i] + G[i, j]
        D[i] = min(D_new[i], D[i])
        t[] = t[] + 1
    end

    return D
end

G: Tensor(Dense(SparseList(Element(Inf))))
source: Scalar(0)
t: Scalar(0)
D: Tensor(Dense(Element(Inf)))
D_new: Tensor(Dense(Element(Inf)))
"""


delta_step_sssp_prgm = """
function delta_step_sssp(G, source, delta)
    G_l = Tensor(size(G, 0), size(G, 1))
    G_h = Tensor(size(G, 0), size(G, 1))
    D = Tensor(size(G, 0))
    D_update = Tensor(size(G, 0))
    D_mask = Tensor(size(G, 0))
    D_visited = Tensor(size(G, 0))

    G_l[i, j] = where(G[i, j] <= delta[], G[i, j], Inf)
    G_h[i, j] = where(G[i, j] > delta[], G[i, j], Inf)

    D[i] = Inf
    D[source[]] = 0.0

    bucket[] = 0
    remaining[] = 1
    while remaining[] > 0
        D_visited[i] = false
        D_mask[i] = (D[i] >= bucket[] * delta[]) and (D[i] < (bucket[] + 1) * delta[])

        while true
            D_update[j] min= where(D_mask[i], D[i], Inf) + G_l[i, j]
            D_visited[i] = D_visited[i] or D_mask[i]
            D_mask[i] = (D_update[i] < D[i]) and (D_update[i] >= bucket[] * delta[]) and (D_update[i] < (bucket[] + 1) * delta[])
            D[i] = min(D[i], D_update[i])

            bucket_size[] = 0
            bucket_size[] += D_mask[i]
            if bucket_size[] == 0
                break
            end
        end

        D_update[j] min= where(D_visited[i], D[i], Inf) + G_h[i, j]
        D[i] = min(D[i], D_update[i])
        bucket[] = bucket[] + 1

        remaining[] = 0
        remaining[] += (D[i] >= bucket[] * delta[]) and (D[i] != Inf)
    end

    return D
end

G: Tensor(Dense(SparseList(Element(Inf))))
source: Scalar(0)
delta: Scalar(0.0)
bucket: Scalar(0)
remaining: Scalar(0)
bucket_size: Scalar(0)
G_l: Tensor(Dense(SparseList(Element(Inf))))
G_h: Tensor(Dense(SparseList(Element(Inf))))
D: Tensor(Dense(Element(Inf)))
D_update: Tensor(SparseByteMap(Element(Inf)))
D_mask: Tensor(SparseByteMap(Element(false)))
D_visited: Tensor(SparseByteMap(Element(false)))
"""
