bfs_prgm = """
function bfs(G, source)
    nG0 = size(G, 0)
    frontier = Tensor(nG0[])
    level = Tensor(nG0[])
    unvisited = Tensor(nG0[])

    frontier[source[]] = true
    unvisited[i] = true
    level_idx[] = 1
    
    nonempty[] = true
    while (nonempty[])
        level[i] = level[i] | (frontier[i] * level_idx[])
        unvisited[i] = unvisited[i] and not frontier[i]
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
nG0: Scalar(0)
"""
