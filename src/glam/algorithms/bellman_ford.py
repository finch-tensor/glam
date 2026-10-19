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
