multi_source_bfs_prgm = """
function multi_source_bfs(G, S)
    nS0 = size(S, 0)
    nG0 = size(G, 0)
    frontier = Tensor(nS0[], nG0[])
    level = Tensor(nS0[], nG0[])
    unvisited = Tensor(nS0[], nG0[])

    frontier[k, j] = S[k, j]
    unvisited[k, i] = true
    level_idx[] = 1
    
    nonempty[] = true
    while (nonempty[])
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
nS0: Scalar(0)
nG0: Scalar(0)
"""
