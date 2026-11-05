# If D does not reach a fixpoint within size(G, 0) rounds then a negative
# weight cycle exists and D is -1
bellman_ford_prgm = """
function bellman_ford(G, source)
    D = Tensor(size(G, 0))
    P = Tensor(size(G, 0))
    D_new = Tensor(size(G, 0))
    D_prev = Tensor(size(G, 0))

    D[i] = Inf
    D[source[]] = 0.0
    t[] = 0
    changed[] = true
    while changed[] and t[] < size(G, 0)
        D_prev[i] = D[i]
        D_new[j] min= D[i] + G[i, j]
        D[i] = min(D_new[i], D[i])
        changed[] or= D[i] != D_prev[i]
        t[] = t[] + 1
    end

    # Negative cycle check
    if changed[]
        D[i] = -1
        return D, P
    end

    # Compute parents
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
D_new: Tensor(Dense(Element(Inf)))
D_prev: Tensor(Dense(Element(Inf)))
P: Tensor(Dense(Element(-1)))
I: Tensor(Dense(SparseList(Element(false))))
"""
