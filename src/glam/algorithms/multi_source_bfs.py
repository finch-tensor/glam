# BFS from several sources at once. Row k of S marks the k-th source, and row
# k of level holds the levels from it, 1 at the source and 0 where unreached.
# visited is only ever or-ed with the frontier, so each level updates it at the
# frontier's entries instead of recomputing it from level over every entry.
multi_source_bfs_prgm = """
function multi_source_bfs(G, S)
    frontier = Tensor(size(S, 0), size(G, 0))
    level = Tensor(size(S, 0), size(G, 0))
    visited = Tensor(size(S, 0), size(G, 0))
    frontier[k, j] = S[k, j]
    level_idx[] = 1
    nonempty[] or= frontier[k, i]
    while nonempty[]
        level[k, i] = level[k, i] | (frontier[k, i] * level_idx[])
        visited[k, i] or= frontier[k, i]
        frontier[k, j] or= frontier[k, i] and G[i, j] and not visited[k, j]
        level_idx[] = level_idx[] + 1
        nonempty[] or= frontier[k, i]
    end
    return level
end

G: Tensor(Dense(SparseList(Element(false))))
S: Tensor(Dense(SparseList(Element(false))))
frontier: Tensor(Dense(SparseByteMap(Element(false)))) | Tensor(Dense(Dense(Element(false))))
level: Tensor(Dense(Dense(Element(0))))
visited: Tensor(Dense(SparseByteMap(Element(false)))) | Tensor(Dense(Dense(Element(false))))
level_idx: Scalar(0)
nonempty: Scalar(false)
"""
