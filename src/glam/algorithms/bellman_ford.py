bellman_ford_prgm = """
function bellman_ford_standard(G, source, max_iter)
    D = Tensor(size(G, 0))
    D[source[]] = 0.0
    t[] = 0
    while t[] < max_iter[]
        D[j] min= D[i] + G[i, j]
        t[] = t[] + 1
    end
    return D
end

G: Tensor(Dense(SparseList(Element(Inf))))
source: Scalar(0)
max_iter: Scalar(0)
t: Scalar(0)
D: Tensor(Dense(Element(Inf)))
"""
