# The k-truss of a symmetric graph without self edges, as LAGraph_KTruss
# (LAGraph experimental) computes it, for k >= 3: each step, the support of
# every remaining edge (i, j), the number of triangles of remaining edges it is
# in, is C{S} = S * S' on the plus-one semiring, and the edges of support less
# than k - 2 are dropped, until a step drops none. C holds the support of each
# edge of the k-truss, and 0 elsewhere.
#
# S holds the support of each remaining edge (at least 1 once a step ran, and 1
# for every edge of G before), so S[i, j] != 0 marks the remaining edges. The
# product reads S' as S_T[j, m] rather than S[m, j], so i, j, m visits every
# tensor in storage order and each entry of the SparseList C is written once.
# As G is symmetric S' is S, but S changes every step, so S_T is its transpose
# taken each step. The dropped edges may stay stored in S as 0, which is why the
# edges are counted with S[i, j] != 0 rather than read off its storage.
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
