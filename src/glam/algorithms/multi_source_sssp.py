multi_source_sssp_prgm = """
function multi_source_sssp(G, S)
    D = Tensor(size(S, 0), size(G, 0))
    D_new = Tensor(size(S, 0), size(G, 0))

    D[k, j] = where(S[k, j], 0.0, Inf)
    fixpoint(D)
        D_new[k, j] min= D[k, i] + G[i, j]
        D[k, i] = min(D_new[k, i], D[k, i])
    end
    return D
end

G: Tensor(Dense(SparseList(Element(Inf))))
S: Tensor(Dense(SparseList(Element(false))))
D: Tensor(Dense(Dense(Element(Inf))))
D_new: Tensor(Dense(Dense(Element(Inf))))
"""
