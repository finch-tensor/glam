# LAGraph_msf, a minimum spanning forest by Boruvka. A is symmetric, stores
# the weight of each edge and is filled with Inf. LAGraph orders the edges of
# a vertex by (weight, the root of the other end) packed in a tuple; here each
# min over tuples is a min over weights followed by a min over the second
# element among the entries of that weight. Since a vector cannot be indexed by
# another, f[f[i]] is a reduction over the k with f[i] == k. Each round
# 1. every vertex takes its least edge to another component,
# 2. every root takes the least edge of its component,
# 3. roots hook onto the root that edge leads to, and of two roots hooked onto
#    each other the lesser stays a root, so its edge is not added twice,
# 4. the least vertex holding its component's edge adds it to the forest,
#    picking the least neighbor among equal edges by min.secondi,
# 5. f is shortcut until every vertex points at its root, and the edges inside
#    a component are dropped.
# Kernels run under @fastmath, which may fold x < Inf to true, so entries are
# compared with Inf by !=, which compares with isequal.
# forest stores each edge of the forest once, and f the root of each vertex.
# S and forest are updated in place under masks, which Finch only supports for
# dense levels, so they are dense.
msf_prgm = """
function msf(A)
    I = diagonal(size(A, 0))
    ids = Tensor(size(A, 0))
    S = Tensor(size(A, 0), size(A, 1))
    forest = Tensor(size(A, 0), size(A, 1))
    picked = Tensor(size(A, 0), size(A, 1))
    f = Tensor(size(A, 0))
    ff = Tensor(size(A, 0))
    parent = Tensor(size(A, 0))
    edge_w = Tensor(size(A, 0))
    edge_j = Tensor(size(A, 0))
    cedge_w = Tensor(size(A, 0))
    cedge_j = Tensor(size(A, 0))
    parent_w = Tensor(size(A, 0))
    parent_j = Tensor(size(A, 0))
    mask = Tensor(size(A, 0))
    least = Tensor(size(A, 0))
    parent_least = Tensor(size(A, 0))
    neighbor = Tensor(size(A, 0))

    ids[j] min= secondi(I[i, j], I[i, j])
    S[i, j] = A[i, j]
    f[i] = ids[i]
    parent[i] = ids[i]
    nedges[] += S[i, j] != Inf
    while nedges[] > 0
        # 1. edge[u] = min over j of (S[u, j], f[j])
        edge_w[u] min= S[u, j]
        edge_j[u] min= where((S[u, j] != Inf) and (S[u, j] == edge_w[u]), f[j], Inf)

        # 2. cedge[r] = min over u with parent[u] == r of edge[u]
        cedge_w[r] min= where(parent[u] == ids[r], edge_w[u], Inf)
        cedge_j[r] min= where((parent[u] == ids[r]) and (edge_w[u] != Inf) and (edge_w[u] == cedge_w[r]), edge_j[u], Inf)

        # 3. Hook roots, and the lesser of two roots hooked onto each other
        # stays a root and adds no edge
        f[u] = where((f[u] == ids[u]) and (cedge_j[u] != Inf), cedge_j[u], f[u])
        ff[i] min= where(f[i] == ids[k], f[k], Inf)
        f[i] = where(ff[i] == ids[i], min(f[i], ids[i]), f[i])
        cedge_w[i] = where(f[i] == ids[i], Inf, cedge_w[i])

        # 4. mask[u] = edge[u] == cedge[parent[u]], for the least such u
        parent_w[u] min= where(parent[u] == ids[r], cedge_w[r], Inf)
        parent_j[u] min= where(parent[u] == ids[r], cedge_j[r], Inf)
        mask[u] = (parent_w[u] != Inf) and (edge_w[u] == parent_w[u]) and (edge_j[u] == parent_j[u])
        least[r] min= where(mask[u] and (parent[u] == ids[r]), ids[u], Inf)
        parent_least[u] min= where(parent[u] == ids[r], least[r], Inf)
        mask[u] = mask[u] and (ids[u] == parent_least[u])

        # The least neighbor j of a masked u along an edge equal to edge[u]
        picked[u, j] = mask[u] and (S[u, j] == edge_w[u]) and (parent[j] == edge_j[u])
        neighbor[u] min= secondi(picked[u, j], ids[j])
        forest[u, j] = where(ids[j] == neighbor[u], S[u, j], forest[u, j])

        # 5. Shortcut f to the roots and drop the edges inside components
        changed[] = true
        while changed[]
            ff[i] min= where(f[i] == ids[k], f[k], Inf)
            changed[] or= ff[i] != f[i]
            f[i] = ff[i]
        end
        parent[i] = f[i]
        S[i, j] = where(parent[i] == parent[j], Inf, S[i, j])
        nedges[] += S[i, j] != Inf
    end
    return forest, f
end

A: Tensor(Dense(SparseList(Element(Inf))))
I: Tensor(Dense(SparseList(Element(false))))
ids: Tensor(Dense(Element(Inf)))
S: Tensor(Dense(Dense(Element(Inf))))
forest: Tensor(Dense(Dense(Element(Inf))))
picked: Tensor(Dense(SparseList(Element(false))))
f: Tensor(Dense(Element(Inf)))
ff: Tensor(Dense(Element(Inf)))
parent: Tensor(Dense(Element(Inf)))
edge_w: Tensor(Dense(Element(Inf)))
edge_j: Tensor(Dense(Element(Inf)))
cedge_w: Tensor(Dense(Element(Inf)))
cedge_j: Tensor(Dense(Element(Inf)))
parent_w: Tensor(Dense(Element(Inf)))
parent_j: Tensor(Dense(Element(Inf)))
mask: Tensor(Dense(Element(false)))
least: Tensor(Dense(Element(Inf)))
parent_least: Tensor(Dense(Element(Inf)))
neighbor: Tensor(Dense(Element(Inf)))
nedges: Scalar(0)
changed: Scalar(false)
"""
