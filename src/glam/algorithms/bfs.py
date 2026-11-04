bfs_prgm = """
function bfs(G, source)
    frontier = Tensor(size(G, 0))
    frontier[source[]] = true
    level = Tensor(size(G, 0))
    unvisited = Tensor(size(G, 0))
    level_idx[] = 1
    nonempty[] or= frontier[i]
    while nonempty[]
        level[i] = level[i] | (frontier[i] * level_idx[])
        unvisited[i] = level[i] == 0
        frontier[j] or= frontier[i] and G[i, j] and unvisited[j]
        level_idx[] = level_idx[] + 1
        nonempty[] or= frontier[i]
    end
    return level
end

G: Tensor(Dense(SparseList(Element(false))))
frontier: Tensor(SparseByteMap(Element(false))) | Tensor(Dense(Element(false)))
level: Tensor(Dense(Element(0)))
unvisited: Tensor(Dense(Element(false))) | Tensor(SparseByteMap(Element(false)))
source: Scalar(0)
level_idx: Scalar(0)
nonempty: Scalar(false)
"""