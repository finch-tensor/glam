# Connected components of an undirected (symmetric) graph, labelled as LAGraph's
# LAGr_ConnectedComponents (FastSV6/7, Boruvka, LACC, FastSV5) label them: every
# node gets the least node of its component.
#
# FastSV, Boruvka and LACC all hook and shortcut a parent vector, which reads
# f[f[i]], a gather glam cannot express (a tensor is only indexed by indices,
# not by the values of another tensor). The labels are instead found by min-label
# propagation: each node starts labelled by itself and takes the least label of
# its neighbours until no label changes. This takes up to diameter + 1 rounds,
# where FastSV takes O(log n), but each round is the min-plus product of
# Bellman-Ford, the form glam's active-set and push-pull optimize.
#
# As in scc, the propagation is written as a min-plus product: W holds 0.0 on
# every edge and Inf elsewhere, and labels are Float64, exact for node indices.
connected_components_prgm = """
function connected_components(G)
    nG0 = size(G, 0)
    nG1 = size(G, 1)
    alive = Tensor(nG0)
    ind = Tensor(nG0)
    W = Tensor(nG0, nG1)
    f = Tensor(nG0)
    t = Tensor(nG0)
    labels = Tensor(nG0)

    alive[i] = true
    ind[i] = secondi(alive[i], alive[i])
    W[i, j] = where(G[i, j], 0.0, Inf)
    f[i] = ind[i] + 0.0
    fixpoint(f)
        t[j] min= f[i] + W[i, j]
        f[i] = min(f[i], t[i])
    end
    labels[i] = f[i]
    return labels
end

G: Tensor(Dense(SparseList(Element(false))))
W: Tensor(Dense(SparseList(Element(Inf))))
alive: Tensor(Dense(Element(false)))
ind: Tensor(Dense(Element(0)))
f: Tensor(Dense(Element(Inf)))
t: Tensor(Dense(Element(Inf)))
labels: Tensor(Dense(Element(0)))
nG0: Scalar(0)
nG1: Scalar(0)
"""
