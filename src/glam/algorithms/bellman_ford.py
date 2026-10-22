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
