# Strongly connected components, as LAGraph_scc computes them: min-label forward
# and backward propagation with edge pruning. Each round, f is the least node
# reaching each node and b the least root (f[u] == u) each node reaches. Nodes
# with f == b form a component labelled f, and edges between nodes that cannot
# share a component are removed, until no edges remain. Each component is
# labelled by its least node.
#
# G holds 0.0 on every edge and Inf elsewhere (the caller passes the graph as
# Float64 with fill Inf), so propagation is a min-plus product whose fixpoints
# active-set rewrites into frontier loops that only push the labels which
# changed, as LAGraph_scc's propagate does by hand. The edges are not reached
# through where(G[i, j], 0.0, Inf) of a boolean G: that operand is hoisted
# inside the fixpoint, where active-set takes it for a second loop-dependent
# argument. The first round is peeled and reads G and its transpose directly,
# so FW and BW are first built by its pruning, after the largest components
# are found and their edges dropped, rather than copied from G up front; no
# trim of trivial components is needed, as the first round finds them. The
# peeled round has temporaries t0 and u0 of its own, since a temporary folded
# by two loops is not taken by active-set's frontier rewrite. Labels are node
# indices, exact in Float64.
scc_prgm = """
function scc(G)
    alive = Tensor(size(G, 0))
    ind = Tensor(size(G, 0))
    labels = Tensor(size(G, 0))
    FW = Tensor(size(G, 0), size(G, 1))
    BW = Tensor(size(G, 0), size(G, 1))
    f = Tensor(size(G, 0))
    b = Tensor(size(G, 0))
    t = Tensor(size(G, 0))
    u = Tensor(size(G, 0))
    t0 = Tensor(size(G, 0))
    u0 = Tensor(size(G, 0))
    found = Tensor(size(G, 0))
    G_T = transpose(G)

    n[] = size(G, 0)
    alive[i] = true
    ind[i] = secondi(alive[i], alive[i])
    labels[i] = where(alive[i], n[], 0)
    f[i] = ind[i] + 0.0
    fixpoint(f)
        t0[j] min= f[i] + G[i, j]
        f[i] = min(f[i], t0[i])
    end
    b[i] = where(f[i] == ind[i], f[i], Inf)
    fixpoint(b)
        u0[j] min= b[i] + G_T[i, j]
        b[i] = min(b[i], u0[i])
    end
    found[i] = f[i] == b[i]
    labels[i] min= where(found[i], f[i], n[])
    FW[i, j] = where((not found[i]) and (not found[j]) and (f[i] == f[j]) and (b[i] == b[j]), G[i, j], Inf)
    BW[i, j] = where((not found[i]) and (not found[j]) and (f[i] == f[j]) and (b[i] == b[j]), G_T[i, j], Inf)
    nvals[] += FW[i, j] == 0.0
    while nvals[] > 0
        f[i] = ind[i] + 0.0
        fixpoint(f)
            t[j] min= f[i] + FW[i, j]
            f[i] = min(f[i], t[i])
        end
        b[i] = where(f[i] == ind[i], f[i], Inf)
        fixpoint(b)
            u[j] min= b[i] + BW[i, j]
            b[i] = min(b[i], u[i])
        end
        found[i] = f[i] == b[i]
        labels[i] min= where(found[i], f[i], n[])
        FW[i, j] = where((not found[i]) and (not found[j]) and (f[i] == f[j]) and (b[i] == b[j]), FW[i, j], Inf)
        BW[i, j] = where((not found[i]) and (not found[j]) and (f[i] == f[j]) and (b[i] == b[j]), BW[i, j], Inf)
        nvals[] += FW[i, j] == 0.0
    end
    labels[i] = where(labels[i] == n[], ind[i], labels[i])
    return labels
end

G: Tensor(Dense(SparseList(Element(Inf))))
G_T: Tensor(Dense(SparseList(Element(Inf))))
FW: Tensor(Dense(SparseList(Element(Inf))))
BW: Tensor(Dense(SparseList(Element(Inf))))
alive: Tensor(Dense(Element(false)))
ind: Tensor(Dense(Element(0)))
labels: Tensor(Dense(Element(0)))
f: Tensor(Dense(Element(Inf)))
b: Tensor(Dense(Element(Inf)))
t: Tensor(Dense(Element(Inf)))
u: Tensor(Dense(Element(Inf)))
t0: Tensor(Dense(Element(Inf)))
u0: Tensor(Dense(Element(Inf)))
found: Tensor(Dense(Element(false)))
n: Scalar(0)
nvals: Scalar(0)
"""
