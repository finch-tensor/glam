# BFS from several sources at once. Row k of S marks the k-th source, and row
# k of level holds the levels from it, 1 at the source and 0 where unreached.
multi_source_bfs_prgm = """
function multi_source_bfs(G, S)
    frontier = Tensor(size(S, 0), size(G, 0))
    level = Tensor(size(S, 0), size(G, 0))
    unvisited = Tensor(size(S, 0), size(G, 0))
    frontier[k, j] = S[k, j]
    level_idx[] = 1
    nonempty[] or= frontier[k, i]
    while nonempty[]
        level[k, i] = level[k, i] | (frontier[k, i] * level_idx[])
        unvisited[k, i] = level[k, i] == 0
        frontier[k, j] or= frontier[k, i] and G[i, j] and unvisited[k, j]
        level_idx[] = level_idx[] + 1
        nonempty[] or= frontier[k, i]
    end
    return level
end

G: Tensor(Dense(SparseList(Element(false))))
S: Tensor(Dense(SparseList(Element(false))))
frontier: Tensor(Dense(SparseByteMap(Element(false)))) | Tensor(Dense(Dense(Element(false))))
level: Tensor(Dense(Dense(Element(0))))
unvisited: Tensor(Dense(Dense(Element(false)))) | Tensor(Dense(SparseByteMap(Element(false))))
level_idx: Scalar(0)
nonempty: Scalar(false)
"""
