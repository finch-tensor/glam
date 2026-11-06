# visited is only ever or-ed with the frontier, so each level updates it at the
# frontier's entries instead of recomputing it from level over every node,
# which on high diameter graphs (roadNet-CA has hundreds of levels) dominates.
bfs_prgm = """
function bfs(G, source)
    frontier = Tensor(size(G, 0))
    frontier[source[]] = true
    level = Tensor(size(G, 0))
    visited = Tensor(size(G, 0))
    level_idx[] = 1
    nonempty[] or= frontier[i]
    while nonempty[]
        level[i] = level[i] | (frontier[i] * level_idx[])
        visited[i] or= frontier[i]
        frontier[j] or= frontier[i] and G[i, j] and not visited[j]
        level_idx[] = level_idx[] + 1
        nonempty[] or= frontier[i]
    end
    return level
end

G: Tensor(Dense(SparseList(Element(false))))
frontier: Tensor(SparseByteMap(Element(false))) | Tensor(Dense(Element(false)))
level: Tensor(Dense(Element(0)))
visited: Tensor(SparseByteMap(Element(false))) | Tensor(Dense(Element(false)))
source: Scalar(0)
level_idx: Scalar(0)
nonempty: Scalar(false)
"""
