bellman_ford_prgm = """
function bellman_ford_standard(G, source)
    D = Tensor(size(G, 0))
    D[source[]] = 0.0
    D_old = Tensor(size(G, 0))
    t[] = 0
    while t[] < size(G, 0) - 1
        D_old[i] = D[i]
        D[j] min= D[i] + G[i, j]
        t[] = t[] + 1
        changed[] or= D[i] != D_old[i]
        if not changed[]
            break
        end
    end
    return D
end

G: Tensor(Dense(SparseList(Element(Inf))))
source: Scalar(0)
t: Scalar(0)
changed: Scalar(false)
D: Tensor(Dense(Element(Inf)))
D_old: Tensor(Dense(Element(Inf)))
"""

bellman_ford_manual_active_set_prgm = """
function bellman_ford_activeset_pass(G, source)
    D = Tensor(size(G, 0))
    D[source[]] = 0.0
    t[] = 0
    D_prev = Tensor(size(G, 0))
    active = Tensor(size(G, 0))
    active_result = Tensor(size(G, 0))
    D_new = Tensor(size(G, 0))
    while t[] < size(G, 0) - 1
        D_prev[i] = D[i]
        D[j] min= D[i] + G[i, j]
        t[] = t[] + 1
        while t[] < size(G, 0) - 1
            active[i] = where(D_prev[i] != D[i], 0.0, Inf)
            D_prev[i] = D[i]
            active_result[j] min= active[i] + G[i, j]
            D_new[j] min= where(active_result[j] != Inf, 0.0, Inf) + D[i] + G[i, j]
            D[j] = where(active_result[j] != Inf, D_new[j], D[j])
            t[] = t[] + 1
        end
        break
    end
    return D
end

G: Tensor(Dense(SparseList(Element(Inf))))
source: Scalar(0)
t: Scalar(0)
D: Tensor(Dense(Element(Inf)))
D_prev: Tensor(Dense(Element(Inf)))
active: Tensor(Dense(Element(Inf)))
active_result: Tensor(Dense(Element(Inf)))
D_new: Tensor(Dense(Element(Inf)))
"""

# bellman_ford_prgm as rewritten by the optimize pipeline, which inserts a
# push-pull traversal.
bellman_ford_manual_push_pull_prgm = """
function bellman_ford_push_pull(G, source)
    D = Tensor(size(G, 0))
    D[source[]] = 0.0
    D_old = Tensor(size(G, 0))
    t[] = 0
    G_T = transpose(G)
    G_degree = out_degree(G)
    while t[] < size(G, 0) - 1
        D_old[i] = D[i]
        fan_out[] += where(D[i] != 0.0, G_degree[i], 0)
        pull_cost[] = size(G, 1)
        push_cost[] = size(D, 0) * (fan_out[] / where(size(D, 0) > 1, size(D, 0), 1))
        if pull_cost[] <= push_cost[]
            D[j] min= D[i] + G_T[j, i]
        else
            D[j] min= D[i] + G[i, j]
        end
        t[] = t[] + 1
        changed[] or= D[i] != D_old[i]
        if not changed[]
            break
        end
    end
    return D
end

G: Tensor(Dense(SparseList(Element(Inf))))
G_T: Tensor(Dense(SparseList(Element(Inf))))
G_degree: Tensor(Dense(Element(0)))
source: Scalar(0)
t: Scalar(0)
changed: Scalar(false)
fan_out: Scalar(0)
pull_cost: Scalar(0)
push_cost: Scalar(0.0)
D: Tensor(Dense(Element(Inf)))
D_old: Tensor(Dense(Element(Inf)))
"""
