# This is a basic bellman ford program without negative cycle check
# and parent calculation
sssp_prgm = """
function sssp(G, source)
    D = Tensor(size(G, 0))
    D_new = Tensor(size(G, 0))

    D[i] = Inf
    D[source[]] = 0.0
    fixpoint(D)
        D_new[j] min= D[i] + G[i, j]
        D[i] = min(D_new[i], D[i])
    end
    return D
end

G: Tensor(Dense(SparseList(Element(Inf))))
source: Scalar(0)
D: Tensor(Dense(Element(Inf)))
D_new: Tensor(Dense(Element(Inf)))
"""
