rich_club_coefficient_prgm = """
function rich_club_coefficient(G)
    nG0 = size(G, 0)
    deg = Tensor(nG0)
    R = Tensor(nG0)
    F = Tensor(nG0)

    deg[i] += G[i, j]
    top[] max= deg[i]
    maxdeg[] = top[]
    rcc = Tensor(maxdeg)
    R[i] = deg[i] > 0
    N[] += R[i]
    E2[] += G[i, j] and R[i] and R[j]
    k[] = 0
    while (k[] < maxdeg[])
        rcc[k[]] = where(N[] > 1, E2[] / (N[] * (N[] - 1.0)), 0.0)
        k[] = k[] + 1
        F[i] = deg[i] == k[]
        out_edges[] += F[i] and G[i, j] and R[j]
        in_edges[] += F[i] and G[i, j] and F[j]
        removed[] += F[i]
        R[i] = R[i] and (not F[i])
        N[] = N[] - removed[]
        E2[] = E2[] - (2 * out_edges[] - in_edges[])
    end
    return rcc
end

G: Tensor(Dense(SparseList(Element(false))))
deg: Tensor(Dense(Element(0)))
R: Tensor(Dense(Element(false))) | Tensor(SparseByteMap(Element(false)))
F: Tensor(SparseByteMap(Element(false))) | Tensor(Dense(Element(false)))
rcc: Tensor(Dense(Element(0.0)))
top: Scalar(-9223372036854775808)
maxdeg: Scalar(0)
N: Scalar(0)
E2: Scalar(0)
k: Scalar(0)
out_edges: Scalar(0)
in_edges: Scalar(0)
removed: Scalar(0)
nG0: Scalar(0)
"""
