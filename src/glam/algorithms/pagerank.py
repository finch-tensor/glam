pagerank_prgm = """
function pagerank(G, damping, tol, itermax)
    rank = Tensor(size(G, 0))
    if size(G, 0) == 0
        return rank
    end
    degree = out_degree(G)
    scale = Tensor(size(G, 0))
    scale[i] = where(degree[i] > 0, degree[i], 1) / damping[]
    rank[i] = 0.0 * degree[i] + 1.0 / size(G, 0)
    previous = Tensor(size(G, 0))
    contribution = Tensor(size(G, 0))
    incoming = Tensor(size(G, 0))
    difference[] = 1.0
    iteration[] = 0
    while iteration[] < itermax[] and difference[] > tol[]
        previous[i] = rank[i]
        contribution[i] = previous[i] / scale[i]
        incoming[j] += contribution[i] * G[i, j]
        rank[i] = incoming[i] + (1.0 - damping[]) / size(G, 0)
        difference[] += where(rank[i] > previous[i], rank[i] - previous[i], previous[i] - rank[i])
        iteration[] = iteration[] + 1
    end
    return rank
end

G: Tensor(Dense(SparseList(Element(false))))
damping: Scalar(0.0)
tol: Scalar(0.0)
itermax: Scalar(0)
rank: Tensor(Dense(Element(0.0)))
degree: Tensor(Dense(Element(0)))
scale: Tensor(Dense(Element(0.0)))
previous: Tensor(Dense(Element(0.0)))
contribution: Tensor(Dense(Element(0.0)))
incoming: Tensor(Dense(Element(0.0)))
difference: Scalar(0.0)
iteration: Scalar(0)
"""
