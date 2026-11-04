# GAP-style PageRank, as LAGr_PageRankGAP computes it. Dangling nodes are
# divided by an out-degree of 1 and their mass is not redistributed. Iterates
# until the L1 change is at most tolerance or after max_iter iterations.
pagerank_prgm = """
function pagerank(G, damping, tolerance, max_iter)
    degree = Tensor(size(G, 0))
    rank = Tensor(size(G, 0))
    weight = Tensor(size(G, 0))
    new_rank = Tensor(size(G, 0))

    degree[i] += G[i, j]
    degree[i] = max(degree[i], 1) / damping[]
    teleport[] = (1.0 - damping[]) / size(G, 0)
    rank[i] = 1.0
    rank[i] = rank[i] / size(G, 0)

    rank_diff[] = 1.0
    iteration[] = 0
    while iteration[] < max_iter[] and rank_diff[] > tolerance[]
        weight[i] = rank[i] / degree[i]
        new_rank[j] += G[i, j] * weight[i]
        rank_diff[] += abs(rank[i] - new_rank[i] - teleport[])
        rank[i] = new_rank[i] + teleport[]
        iteration[] = iteration[] + 1
    end
    return rank
end

G: Tensor(Dense(SparseList(Element(false))))
damping: Scalar(0.0)
tolerance: Scalar(0.0)
max_iter: Scalar(0)
degree: Tensor(Dense(Element(0.0)))
rank: Tensor(Dense(Element(0.0)))
weight: Tensor(Dense(Element(0.0)))
new_rank: Tensor(Dense(Element(0.0)))
teleport: Scalar(0.0)
rank_diff: Scalar(0.0)
iteration: Scalar(0)
"""
