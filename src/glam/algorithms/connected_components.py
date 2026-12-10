connected_components_prgm = """
function connected_components(G)
    nG0 = size(G, 0)
    nG1 = size(G, 1)
    W = Tensor(nG0, nG1)
    L_new = Tensor(nG0)

    L = arange(nG0)
    W[i, j] = where(G[i, j], 0.0, Inf)
    fixpoint(L)
        L_new[j] min= L[i] + W[i, j]
        L[i] = min(L[i], L_new[i])
    end
    return L
end

G: Tensor(Dense(SparseList(Element(false))))
W: Tensor(Dense(SparseList(Element(Inf))))
L: Tensor(Dense(Element(0)))
L_new: Tensor(Dense(Element(Inf)))
nG0: Scalar(0)
nG1: Scalar(0)
"""
