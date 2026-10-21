bfs_prgm = """
function bfs(G, source)
    frontier = Tensor(size(G, 0))
    frontier[source[]] = true
    visited = Tensor(size(G, 0))
    level_idx[] = 1
    fnz_count[] = 1
    while fnz_count[] > 0
        visited[i] = visited[i] | (frontier[i] * level_idx[])
        frontier[j] or= frontier[i] and G[i, j] and (visited[j] == 0)
        fnz_count[] += frontier[i]
        level_idx[] = level_idx[] + 1
    end
    return visited
end

G: Tensor(Dense(SparseList(Element(false))))
frontier: Tensor(SparseByteMap(Element(false)))
visited: Tensor(Dense(Element(0)))
source: Scalar(0)
level_idx: Scalar(0)
fnz_count: Scalar(0)
"""

bfs_manual_push_pull_prgm = """
function bfs(G, G_T, source)
    n[] = size(G, 0)
    frontier = Tensor(n[])
    frontier[source[]] = true
    visited = Tensor(n[])
    level_idx[] = 1
    fnz_count[] = 1
    nnz_not_visited[] = n[]
    while fnz_count[] > 0
        visited[i] = visited[i] | (frontier[i] * level_idx[])
        nnz_not_visited[] = nnz_not_visited[] - fnz_count[]
        if fnz_count[] / n[] > 0.03 or nnz_not_visited[] < fnz_count[]
            frontier[j] or= frontier[i] and G_T[j, i] and (visited[j] == 0)
        else
            frontier[j] or= frontier[i] and G[i, j] and (visited[j] == 0)
        end
        fnz_count[] += frontier[i]
        level_idx[] = level_idx[] + 1
    end
    return visited
end

G: Tensor(Dense(SparseList(Element(false))))
G_T: Tensor(Dense(SparseList(Element(false))))
visited: Tensor(Dense(Element(0)))
frontier: Tensor(SparseByteMap(Element(false)))
source: Scalar(0)
n: Scalar(0)
level_idx: Scalar(0)
fnz_count: Scalar(0)
nnz_not_visited: Scalar(0)
"""

bfs_manual_push_pull_2_prgm = """
function bfs(G, G_T, out_degree, source)
    n[] = size(G, 0)
    frontier = Tensor(n[])
    frontier[source[]] = true
    visited = Tensor(n[])
    level_idx[] = 1
    fnz_count[] = 1
    nnz_not_visited[] = n[]
    while fnz_count[] > 0
        visited[i] = visited[i] | (frontier[i] * level_idx[])
        nnz_not_visited[] = nnz_not_visited[] - fnz_count[]
        fnz_expected[] += frontier[i] * out_degree[i]
        if nnz_not_visited[] < fnz_expected[]
            frontier[j] or= frontier[i] and G_T[j, i] and (visited[j] == 0)
        else
            frontier[j] or= frontier[i] and G[i, j] and (visited[j] == 0)
        end
        fnz_count[] += frontier[i]
        level_idx[] = level_idx[] + 1
    end
    return visited
end

G: Tensor(Dense(SparseList(Element(false))))
G_T: Tensor(Dense(SparseList(Element(false))))
visited: Tensor(Dense(Element(0)))
frontier: Tensor(SparseByteMap(Element(false)))
out_degree: Tensor(Dense(Element(0)))
source: Scalar(0)
n: Scalar(0)
level_idx: Scalar(0)
fnz_count: Scalar(0)
nnz_not_visited: Scalar(0)
fnz_expected: Scalar(0)
"""

bfs_manual_push_pull_3_prgm = """
function bfs(G, G_T, source)
    n[] = size(G, 0)
    out_degree = Tensor(n[])
    out_degree[i] += G[i, j]
    frontier = Tensor(n[])
    frontier[source[]] = true
    visited = Tensor(n[])
    level_idx[] = 1
    fnz_count[] = 1
    nnz_not_visited[] = n[]
    while fnz_count[] > 0
        visited[i] = visited[i] | (frontier[i] * level_idx[])
        nnz_not_visited[] = nnz_not_visited[] - fnz_count[]
        fnz_expected[] += frontier[i] * out_degree[i]
        if nnz_not_visited[] < fnz_expected[]
            frontier[j] or= frontier[i] and G_T[j, i] and (visited[j] == 0)
        else
            frontier[j] or= frontier[i] and G[i, j] and (visited[j] == 0)
        end
        fnz_count[] += frontier[i]
        level_idx[] = level_idx[] + 1
    end
    return visited
end

G: Tensor(Dense(SparseList(Element(false))))
G_T: Tensor(Dense(SparseList(Element(false))))
visited: Tensor(Dense(Element(0)))
frontier: Tensor(SparseByteMap(Element(false)))
out_degree: Tensor(Dense(Element(0)))
source: Scalar(0)
n: Scalar(0)
level_idx: Scalar(0)
fnz_count: Scalar(0)
nnz_not_visited: Scalar(0)
fnz_expected: Scalar(0)
"""
