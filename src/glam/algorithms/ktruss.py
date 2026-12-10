ktruss_prgm = """
function ktruss(G, k)
    nG0 = size(G, 0)
    nG1 = size(G, 1)
    S = Tensor(nG0, nG1)
    C = Tensor(nG0, nG1)

    S[i, j] = G[i, j] * 1
    last[] += G[i, j]
    nvals[] = 0
    changed[] = true
    while (changed[])
        S_T = transpose(S)
        C[i, j] += (S[i, j] != 0) * (S[i, m] != 0) * (S_T[j, m] != 0)
        S[i, j] = where(C[i, j] >= k[] - 2, C[i, j], 0)
        nvals[] += S[i, j] != 0
        changed[] = nvals[] != last[]
        last[] = nvals[]
    end
    return S
end

G: Tensor(Dense(SparseList(Element(false))))
k: Scalar(0)
S: Tensor(Dense(SparseList(Element(0))))
S_T: Tensor(Dense(SparseList(Element(0))))
C: Tensor(Dense(SparseList(Element(0))))
last: Scalar(0)
nvals: Scalar(0)
changed: Scalar(false)
nG0: Scalar(0)
nG1: Scalar(0)
"""
