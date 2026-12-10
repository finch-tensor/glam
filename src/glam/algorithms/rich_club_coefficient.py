rich_club_coefficient_prgm = """
function rich_club_coefficient(G)
    nG0 = size(G, 0)
    deg = Tensor(nG0)

    deg[i] += G[i, j]
    maxdeg[] max= deg[i]
    rcc = Tensor(maxdeg)
    k[] = 0
    while (k[] < maxdeg[])
        N[] += deg[i] > k[]
        E[] += G[i, j] and (deg[i] > k[]) and (deg[j] > k[])
        rcc[k[]] = where(N[] > 1, E[] / (N[] * (N[] - 1.0)), 0.0)
        k[] = k[] + 1
    end
    return rcc
end

G: Tensor(Dense(SparseList(Element(false))))
deg: Tensor(Dense(Element(0)))
rcc: Tensor(Dense(Element(0.0)))
maxdeg: Scalar(0)
N: Scalar(0)
E: Scalar(0)
k: Scalar(0)
nG0: Scalar(0)
"""
