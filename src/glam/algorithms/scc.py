scc_prgm = """
function scc(G)
    nG0 = size(G, 0)
    nG1 = size(G, 1)
    FW = Tensor(nG0, nG1)
    BW = Tensor(nG0, nG1)
    f = Tensor(nG0)
    b = Tensor(nG0)
    f_new = Tensor(nG0)
    b_new = Tensor(nG0)
    found = Tensor(nG0)
    labels = Tensor(nG0)
    keep = Tensor(nG0, nG1)
    G_T = transpose(G)

    ind = arange(nG0)
    labels[i] = nG0[]
    FW[i, j] = G[i, j]
    BW[i, j] = G_T[i, j]
    nvals[] = 1
    while (nvals[] > 0)
        f[i] = ind[i]
        fixpoint(f)
            f_new[j] min= first(f[i], FW[i, j])
            f[i] = min(f[i], f_new[i])
        end
        
        b[i] = where(f[i] == ind[i], f[i], Inf)
        fixpoint(b)
            b_new[j] min= first(b[i], BW[i, j])
            b[i] = min(b[i], b_new[i])
        end

        found[i] = f[i] == b[i]
        keep[i, j] = (not found[i]) and (f[i] == f[j]) and (b[i] == b[j])
        FW[i, j] = where(keep[i, j], FW[i, j], false)
        BW[i, j] = where(keep[i, j], BW[i, j], false)

        labels[i] min= where(found[i], f[i], nG0[])
        nvals[] += keep[i, j]
    end
    return labels
end

G: Tensor(Dense(SparseList(Element(false))))
G_T: Tensor(Dense(SparseList(Element(false))))
FW: Tensor(Dense(SparseList(Element(false))))
BW: Tensor(Dense(SparseList(Element(false))))
ind: Tensor(Dense(Element(0)))
labels: Tensor(Dense(Element(0)))
f: Tensor(Dense(Element(Inf)))
b: Tensor(Dense(Element(Inf)))
f_new: Tensor(Dense(Element(Inf)))
b_new: Tensor(Dense(Element(Inf)))
found: Tensor(Dense(Element(false)))
keep: Tensor(Dense(SparseList(Element(false))))
nvals: Scalar(0)
nG0: Scalar(0)
nG1: Scalar(0)
"""
