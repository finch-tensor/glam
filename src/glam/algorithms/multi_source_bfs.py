# BFS from several sources at once. Row k of S marks the k-th source, and row
# k of level holds the levels from it, 1 at the source and 0 where unreached.
# As in bfs, unvisited starts full and only loses the frontier's entries, so
# each level updates it in place instead of recomputing it from level over
# every entry. Unlike bfs it stays dense: Finch updates a SparseByteMap in
# place by walking all of its stored entries, and with many sources even a
# tenth of size(S, 0) * size(G, 0) is millions of entries, which every one of
# the hundreds of levels of a high diameter graph (roadNet-CA) would walk to
# clear the few entries of the frontier.
multi_source_bfs_prgm = """
function multi_source_bfs(G, S)
    frontier = Tensor(size(S, 0), size(G, 0))
    level = Tensor(size(S, 0), size(G, 0))
    unvisited = Tensor(size(S, 0), size(G, 0))
    frontier[k, j] = S[k, j]
    unvisited[k, i] = true
    level_idx[] = 1
    nonempty[] = true
    while nonempty[]
        level[k, i] = level[k, i] | (frontier[k, i] * level_idx[])
        unvisited[k, i] = unvisited[k, i] and not frontier[k, i]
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
unvisited: Tensor(Dense(Dense(Element(false))))
level_idx: Scalar(0)
nonempty: Scalar(false)
"""
