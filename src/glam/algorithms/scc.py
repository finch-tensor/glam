scc_prgm = """
function scc(G)
    nG0 = size(G, 0)
    nG1 = size(G, 1)
    labels = Tensor(nG0[])
    FW = Tensor(nG0[], nG1[])
    BW = Tensor(nG0[], nG1[])
    f = Tensor(nG0[])
    b = Tensor(nG0[])
    t = Tensor(nG0[])
    u = Tensor(nG0[])
    found = Tensor(nG0[])
    G_T = transpose(G)

    ind = arange(nG0[])
    outdeg = outdegree(G)
    indeg = outdegree(G_T)
    labels[i] = where((outdeg[i] > 0.0) and (indeg[i] > 0.0), nG0[], ind[i])
    FW[i, j] = where(labels[i] == labels[j], G[i, j], false)
    BW[i, j] = where(labels[i] == labels[j], G_T[i, j], false)
    nvals[] += FW[i, j]
    while (nvals[] > 0)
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
        labels[i] min= where(found[i], f[i], nG0[])
        FW[i, j] = where((not found[i]) and (f[i] == f[j]) and (b[i] == b[j]), FW[i, j], false)
        BW[i, j] = where((not found[i]) and (f[i] == f[j]) and (b[i] == b[j]), BW[i, j], false)
        nvals[] += FW[i, j]
    end
    labels[i] = where(labels[i] == nG0[], ind[i], labels[i])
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
nvals: Scalar(0)
nG0: Scalar(0)
nG1: Scalar(0)
"""
