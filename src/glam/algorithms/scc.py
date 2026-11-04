# Strongly connected components by min-label propagation, as LAGraph_scc
# computes them. Each round, f is the least node reaching each node and b the
# least root (f[u] == u) each node reaches. Nodes with f == b form a component
# labelled f, and edges between nodes that cannot share a component are
# removed, until no edges remain. Each component is labelled by its least node.
scc_prgm = """
function scc(G)
    alive = Tensor(size(G, 0))
    ind = Tensor(size(G, 0))
    has_out = Tensor(size(G, 0))
    has_in = Tensor(size(G, 0))
    labels = Tensor(size(G, 0))
    FW = Tensor(size(G, 0), size(G, 1))
    BW = Tensor(size(G, 0), size(G, 1))
    f = Tensor(size(G, 0))
    b = Tensor(size(G, 0))
    t = Tensor(size(G, 0))
    u = Tensor(size(G, 0))
    found = Tensor(size(G, 0))
    G_T = transpose(G)

    n[] = size(G, 0)
    alive[i] = true
    ind[i] = secondi(alive[i], alive[i])
    # Nodes without both incoming and outgoing edges are components of their own
    has_out[i] or= G[i, j]
    has_in[j] or= G[i, j]
    labels[i] = where(has_out[i] and has_in[i], n[], ind[i])
    FW[i, j] = G[i, j] and (labels[i] == labels[j])
    BW[i, j] = G_T[i, j] and (labels[i] == labels[j])
    nvals[] += FW[i, j]
    while nvals[] > 0
        f[i] = ind[i]
        fixpoint(f)
            t[j] min= second(FW[i, j], f[i])
            f[i] = min(f[i], t[i])
        end
        b[i] = where(f[i] == ind[i], ind[i], 9223372036854775807)
        fixpoint(b)
            u[j] min= second(BW[i, j], b[i])
            b[i] = min(b[i], u[i])
        end
        found[i] = f[i] == b[i]
        labels[i] min= where(found[i], f[i], 9223372036854775807)
        FW[i, j] = FW[i, j] and (not found[i]) and (not found[j]) and (f[i] == f[j]) and (b[i] == b[j])
        BW[i, j] = BW[i, j] and (not found[i]) and (not found[j]) and (f[i] == f[j]) and (b[i] == b[j])
        nvals[] += FW[i, j]
    end
    labels[i] = where(labels[i] == n[], ind[i], labels[i])
    return labels
end

G: Tensor(Dense(SparseList(Element(false))))
G_T: Tensor(Dense(SparseList(Element(false))))
FW: Tensor(Dense(SparseList(Element(false))))
BW: Tensor(Dense(SparseList(Element(false))))
alive: Tensor(Dense(Element(false)))
ind: Tensor(Dense(Element(0)))
has_out: Tensor(Dense(Element(false)))
has_in: Tensor(Dense(Element(false)))
labels: Tensor(Dense(Element(0)))
f: Tensor(Dense(Element(9223372036854775807)))
b: Tensor(Dense(Element(9223372036854775807)))
t: Tensor(Dense(Element(9223372036854775807)))
u: Tensor(Dense(Element(9223372036854775807)))
found: Tensor(Dense(Element(false)))
n: Scalar(0)
nvals: Scalar(0)
"""
