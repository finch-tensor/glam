# LAGraph_scc without its trimming of vertices without in or out edges. Each
# round, f[u] is the least id of an active vertex that reaches u, by min.first
# propagation over the active part of G. The roots, with f[r] == r, then
# propagate back over the edges whose ends share f, so b[u] == f[u] exactly
# when u is in the strongly connected component of f[u]. Restricting the
# backward edges to equal f stands in for LAGraph's removal of the edges
# between vertices of different (f, b), and gives the same components. Each
# vertex is labeled with the least vertex id of its component.
scc_prgm = """
function scc(G)
    GT = transpose(G)
    I = diagonal(size(G, 0))
    ids = Tensor(size(G, 0))
    active = Tensor(size(G, 0))
    labels = Tensor(size(G, 0))
    f = Tensor(size(G, 0))
    b = Tensor(size(G, 0))
    t = Tensor(size(G, 0))
    FW = Tensor(size(G, 0), size(G, 1))
    BW = Tensor(size(G, 0), size(G, 1))

    ids[j] min= secondi(I[i, j], I[i, j])
    active[i] = true
    labels[i] = Inf
    remaining[] = size(G, 0)
    while remaining[] > 0
        # Forward: f[u] is the least active vertex that reaches u
        FW[i, j] = G[i, j] and active[i] and active[j]
        f[i] = where(active[i], ids[i], Inf)
        changed[] = true
        while changed[]
            t[j] min= first(f[i], FW[i, j])
            changed[] or= min(f[j], t[j]) != f[j]
            f[j] = min(f[j], t[j])
        end

        # Backward from the roots, over edges between vertices of equal f
        BW[i, j] = GT[i, j] and active[i] and active[j] and (f[i] == f[j])
        b[i] = where(active[i] and (f[i] == ids[i]), ids[i], Inf)
        changed[] = true
        while changed[]
            t[j] min= first(b[i], BW[i, j])
            changed[] or= min(b[j], t[j]) != b[j]
            b[j] = min(b[j], t[j])
        end

        labels[i] = where(active[i] and (f[i] == b[i]), f[i], labels[i])
        active[i] = active[i] and not (f[i] == b[i])
        remaining[] += active[i]
    end
    return labels
end

G: Tensor(Dense(SparseList(Element(false))))
GT: Tensor(Dense(SparseList(Element(false))))
I: Tensor(Dense(SparseList(Element(false))))
FW: Tensor(Dense(SparseList(Element(false))))
BW: Tensor(Dense(SparseList(Element(false))))
ids: Tensor(Dense(Element(Inf)))
active: Tensor(Dense(Element(false)))
labels: Tensor(Dense(Element(Inf)))
f: Tensor(Dense(Element(Inf)))
b: Tensor(Dense(Element(Inf)))
t: Tensor(Dense(Element(Inf)))
remaining: Scalar(0)
changed: Scalar(false)
"""
