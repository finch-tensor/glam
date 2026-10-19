bfs_prgm = """
function bfs(G, source)
    visited = Tensor(size(G, 0))
    frontier = Tensor(size(G, 0))
    frontier[source[]] = true
    level = Tensor(size(G, 0))
    level_idx[] = 1
    fnz_count[] = 1
    while fnz_count[] > 0
        level[i] = level[i] | (frontier[i] * level_idx[])
        visited[i] = visited[i] or frontier[i]
        frontier[j] or= frontier[i] and G[i, j] and not visited[j]
        fnz_count[] += frontier[i]
        level_idx[] = level_idx[] + 1
    end
    return level
end

G: Tensor(Dense(SparseList(Element(false))))
visited: Tensor(Dense(Element(false)))
frontier: Tensor(SparseByteMap(Element(false)))
level: Tensor(Dense(Element(0)))
source: Scalar(0)
level_idx: Scalar(0)
fnz_count: Scalar(0)
"""
