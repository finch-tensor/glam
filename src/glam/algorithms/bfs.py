bfs_prgm = """
function bfs(G, source)
    frontier = Tensor(size(G, 0))
    frontier[source[]] = true
    visited = Tensor(size(G, 0))
    level_idx[] = 1
    fixpoint(frontier)
        visited[i] = visited[i] | (frontier[i] * level_idx[])
        frontier[j] or= frontier[i] and G[i, j] and (visited[j] == 0)
        level_idx[] = level_idx[] + 1
    end
    return visited
end

G: Tensor(Dense(SparseList(Element(false))))
frontier: Tensor(SparseByteMap(Element(false)))
visited: Tensor(Dense(Element(0)))
source: Scalar(0)
level_idx: Scalar(0)
"""