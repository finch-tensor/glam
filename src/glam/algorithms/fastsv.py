# LG_CC_FastSV7 without its sampling phase. G is symmetric, and each vertex is
# labeled with the least vertex id of its component. Labels are floats, so
# Inf is the identity of the min= reductions that compute them. Since a
# vector cannot be indexed by another, parent[parent[i]] is a reduction over
# the k with parent[i] == k, and so is the scatter of hooking.
fastsv_prgm = """
function fastsv(G)
    I = diagonal(size(G, 0))
    ids = Tensor(size(G, 0))
    parent = Tensor(size(G, 0))
    parent2 = Tensor(size(G, 0))
    hooks = Tensor(size(G, 0))
    mngp = Tensor(size(G, 0))
    mngp_new = Tensor(size(G, 0))
    gp = Tensor(size(G, 0))
    gp_new = Tensor(size(G, 0))

    ids[j] min= secondi(I[i, j], I[i, j])

    # parent[i] = min(i, the least neighbor of i), by min.secondi
    parent[i] min= secondi(G[i, j], ids[j])
    parent[i] = min(parent[i], ids[i])
    gp[i] = parent[i]
    mngp[i] = parent[i]

    changed[] = true
    while changed[]
        # mngp = min(mngp, G min.second gp)
        mngp_new[i] min= second(G[i, j], gp[j])
        mngp[i] = min(mngp[i], mngp_new[i])
        parent2[i] = min(mngp[i], gp[i])

        # Stochastic hooking, parent2[parent[j]] min= mngp[j]
        hooks[k] min= where(parent[j] == ids[k], mngp[j], Inf)
        parent2[k] = min(parent2[k], hooks[k])

        # Aggressive hooking and shortcutting
        parent[i] = min(parent[i], parent2[i])

        # gp = parent[parent]
        gp_new[i] min= where(parent[i] == ids[k], parent[k], Inf)
        changed[] or= gp_new[i] != gp[i]
        gp[i] = gp_new[i]
    end
    return parent
end

G: Tensor(Dense(SparseList(Element(false))))
I: Tensor(Dense(SparseList(Element(false))))
ids: Tensor(Dense(Element(Inf)))
parent: Tensor(Dense(Element(Inf)))
parent2: Tensor(Dense(Element(Inf)))
hooks: Tensor(Dense(Element(Inf)))
mngp: Tensor(Dense(Element(Inf)))
mngp_new: Tensor(Dense(Element(Inf)))
gp: Tensor(Dense(Element(Inf)))
gp_new: Tensor(Dense(Element(Inf)))
changed: Scalar(false)
"""
