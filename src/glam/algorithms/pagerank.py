# GAP-style PageRank, as LAGr_PageRankGAP computes it. Dangling nodes are
# divided by an out-degree of 1 and their mass is not redistributed. Iterates
# until the L1 change is at most tol or after itermax iterations.
pagerank_prgm = """
function pagerank(G, damping, tol, itermax)
    deg = Tensor(size(G, 0))
    d = Tensor(size(G, 0))
    r = Tensor(size(G, 0))
    r_new = Tensor(size(G, 0))
    w = Tensor(size(G, 0))
    t = Tensor(size(G, 0))

    deg[i] += G[i, j]
    d[i] = max(deg[i], 1) / damping[]
    teleport[] = (1.0 - damping[]) / size(G, 0)
    r[i] = 1.0
    r[i] = r[i] / size(G, 0)
    rdiff[] = 1.0
    iters[] = 0
    while iters[] < itermax[] and rdiff[] > tol[]
        w[i] = r[i] / d[i]
        t[j] += G[i, j] * w[i]
        r_new[j] = t[j] + teleport[]
        rdiff[] += max(r[i] - r_new[i], r_new[i] - r[i])
        r[i] = r_new[i]
        iters[] = iters[] + 1
    end
    return r
end

G: Tensor(Dense(SparseList(Element(false))))
damping: Scalar(0.0)
tol: Scalar(0.0)
itermax: Scalar(0)
deg: Tensor(Dense(Element(0)))
d: Tensor(Dense(Element(0.0)))
r: Tensor(Dense(Element(0.0)))
r_new: Tensor(Dense(Element(0.0)))
w: Tensor(Dense(Element(0.0)))
t: Tensor(Dense(Element(0.0)))
teleport: Scalar(0.0)
rdiff: Scalar(0.0)
iters: Scalar(0)
"""
