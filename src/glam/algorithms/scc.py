scc_prgm = """
function scc(G)
    labels = Tensor(size(G, 0))
    FW = Tensor(size(G, 0), size(G, 1))
    BW = Tensor(size(G, 0), size(G, 1))
    f = Tensor(size(G, 0))
    b = Tensor(size(G, 0))
    t = Tensor(size(G, 0))
    u = Tensor(size(G, 0))
    found = Tensor(size(G, 0))
    G_T = transpose(G)

    n[] = size(G, 0)
    ind = arange(n[])
    outdeg = outdegree(G)
    indeg = outdegree(G_T)
    labels[i] = where((outdeg[i] > 0.0) and (indeg[i] > 0.0), n[], ind[i])
    FW[i, j] = where(labels[i] == labels[j], G[i, j], false)
    BW[i, j] = where(labels[i] == labels[j], G_T[i, j], false)
    nvals[] += FW[i, j]
    while nvals[] > 0
        f[i] = ind[i]
        fixpoint(f)
            t[j] min= first(f[i], FW[i, j])
            f[i] = min(f[i], t[i])
        end
        b[i] = where(f[i] == ind[i], f[i], Inf)
        fixpoint(b)
            u[j] min= first(b[i], BW[i, j])
            b[i] = min(b[i], u[i])
        end
        found[i] = f[i] == b[i]
        labels[i] min= where(found[i], f[i], n[])
        FW[i, j] = where((not found[i]) and (f[i] == f[j]) and (b[i] == b[j]), FW[i, j], false)
        BW[i, j] = where((not found[i]) and (f[i] == f[j]) and (b[i] == b[j]), BW[i, j], false)
        nvals[] += FW[i, j]
    end
    labels[i] = where(labels[i] == n[], ind[i], labels[i])
    return labels
end

G: Tensor(Dense(SparseList(Element(false))))
G_T: Tensor(Dense(SparseList(Element(false))))
FW: Tensor(Dense(SparseList(Element(false))))
BW: Tensor(Dense(SparseList(Element(false))))
ind: Tensor(Dense(Element(0)))
outdeg: Tensor(Dense(Element(0.0)))
indeg: Tensor(Dense(Element(0.0)))
labels: Tensor(Dense(Element(0)))
f: Tensor(Dense(Element(Inf)))
b: Tensor(Dense(Element(Inf)))
t: Tensor(Dense(Element(Inf)))
u: Tensor(Dense(Element(Inf)))
found: Tensor(Dense(Element(false)))
n: Scalar(0)
nvals: Scalar(0)
"""
