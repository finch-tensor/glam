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
