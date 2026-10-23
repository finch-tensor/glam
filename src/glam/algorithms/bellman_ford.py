# If the algorithm does not converge in size(G, 0)
# runs then a negative weight cycle exists and return -1
bellman_ford_prgm = """
function bellman_ford_standard(G, source)
    D = Tensor(size(G, 0))
    D_old = Tensor(size(G, 0))
    P = Tensor(size(G, 0))
    
    D[source[]] = 0.0
    t[] = 0
    changed[] = false
    while t[] < size(G, 0)
        D_old[i] = D[i]
        D[j] min= D[i] + G[i, j]
        t[] = t[] + 1
        changed[] or= D[i] != D_old[i]
        if not changed[]
            break
        end
    end

    if changed[]
        D[i] = -1
        return D, P
    end

    I = diagonal(size(G, 0))
    P[j] argmin= D[i] + where(I[i, j], Inf, G[i, j])
    P[source[]] = -1
    return D, P
end

G: Tensor(Dense(SparseList(Element(Inf))))
source: Scalar(0)
t: Scalar(0)
changed: Scalar(false)
D: Tensor(Dense(Element(Inf)))
D_old: Tensor(Dense(Element(Inf)))
P: Tensor(Dense(Element(-1)))
I: Tensor(Dense(SparseList(Element(false))))
"""


bellman_ford_manual_opt_prgm = """
function bellman_ford_push_pull(G, source)
    D = Tensor(size(G, 0))
    D[source[]] = 0.0
    D_old = Tensor(size(G, 0))
    t[] = 0
    D_prev = Tensor(size(G, 0))
    active = Tensor(size(G, 0))
    active_result = Tensor(size(G, 0))
    D_new = Tensor(size(G, 0))
    while t[] < size(G, 0) - 1
        D_old[i] = D[i]
        D_prev[i] = D[i]
        D[j] min= D[i] + G[i, j]
        t[] = t[] + 1
        changed[] or= D[i] != D_old[i]
        if not changed[]
            break
        end
        G_T_active = transpose(G)
        G_stored_active = stored(G)
        G_T_new = transpose(G)
        G_stored_new = stored(G)
        while t[] < size(G, 0) - 1
            D_old[i] = D[i]
            active[i] = where(D_prev[i] != D[i], 0.0, Inf)
            D_prev[i] = D[i]
            pull_cost_active[] = size(G_T_active, 0)
            push_cost_active[] = min(size(active, 0), size(G, 0)) * (G_stored_active[] / where(size(G, 0) > 1, size(G, 0), 1))
            if pull_cost_active[] <= push_cost_active[]
                active_result[j] min= active[i] + G_T_active[j, i]
            else
                active_result[j] min= active[i] + G[i, j]
            end
            pull_cost_new[] = min(size(active_result, 0), size(G_T_new, 0))
            push_cost_new[] = min(size(D, 0), size(G, 0)) * min(size(active_result, 0), G_stored_new[] / where(size(G, 0) > 1, size(G, 0), 1))
            if pull_cost_new[] <= push_cost_new[]
                D_new[j] min= where(active_result[j] != Inf, 0.0, Inf) + D[i] + G_T_new[j, i]
            else
                D_new[j] min= where(active_result[j] != Inf, 0.0, Inf) + D[i] + G[i, j]
            end
            D[j] = where(active_result[j] != Inf, D_new[j], D[j])
            t[] = t[] + 1
            changed[] or= D[i] != D_old[i]
            if not changed[]
                break
            end
        end
        break
    end
    return D
end

G: Tensor(Dense(SparseList(Element(Inf))))
G_T_active: Tensor(Dense(SparseList(Element(Inf))))
G_T_new: Tensor(Dense(SparseList(Element(Inf))))
G_stored_active: Scalar(0)
G_stored_new: Scalar(0)
source: Scalar(0)
t: Scalar(0)
changed: Scalar(false)
pull_cost_active: Scalar(0)
push_cost_active: Scalar(0.0)
pull_cost_new: Scalar(0)
push_cost_new: Scalar(0.0)
D: Tensor(Dense(Element(Inf)))
D_old: Tensor(Dense(Element(Inf)))
D_prev: Tensor(Dense(Element(Inf)))
active: Tensor(Dense(Element(Inf)))
active_result: Tensor(Dense(Element(Inf)))
D_new: Tensor(Dense(Element(Inf)))
"""
