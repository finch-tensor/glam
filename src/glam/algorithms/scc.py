scc_prgm = """
function scc(G)
    labels = Tensor(size(G, 0))
    indices = Tensor(size(G, 0))
    forward = Tensor(size(G, 0))
    backward = Tensor(size(G, 0))
    candidate = Tensor(size(G, 0))
    next_label = Tensor(size(G, 0))
    active = Tensor(size(G, 0))
    assigned = Tensor(size(G, 0))
    has_out = Tensor(size(G, 0))
    has_in = Tensor(size(G, 0))
    FW = Tensor(size(G, 0), size(G, 1))
    vertex[] = 0
    while vertex[] < size(G, 0)
        indices[vertex[]] = vertex[]
        vertex[] = vertex[] + 1
    end
    has_out[i] or= G[i, j]
    has_in[j] or= G[i, j]
    labels[i] = where(has_out[i] and has_in[i], size(G, 0), indices[i])
    FW[i, j] = G[i, j] and (labels[i] == labels[j])
    BW = transpose(FW)
    edges[] += FW[i, j]
    while edges[] > 0
        forward[i] = indices[i]
        active[i] = labels[i] == size(G, 0)
        changed[] = true
        while changed[]
            candidate[j] min= where(active[i] and FW[i, j], forward[i], 9223372036854775807)
            next_label[i] = min(forward[i], candidate[i])
            active[i] = next_label[i] != forward[i]
            forward[i] = next_label[i]
            changed[] or= active[i]
        end
        active[i] = forward[i] == indices[i]
        backward[i] = where(active[i], indices[i], size(G, 0))
        changed[] = true
        while changed[]
            candidate[j] min= where(active[i] and BW[i, j], backward[i], 9223372036854775807)
            next_label[i] = min(backward[i], candidate[i])
            active[i] = next_label[i] != backward[i]
            backward[i] = next_label[i]
            changed[] or= active[i]
        end
        assigned[i] = forward[i] == backward[i]
        labels[i] = where(assigned[i], min(labels[i], forward[i]), labels[i])
        FW[i, j] = FW[i, j] and (not assigned[i]) and (not assigned[j]) and (forward[i] == forward[j]) and (backward[i] == backward[j])
        BW[i, j] = BW[i, j] and (not assigned[i]) and (not assigned[j]) and (forward[i] == forward[j]) and (backward[i] == backward[j])
        edges[] += FW[i, j]
    end
    labels[i] = where(labels[i] == size(G, 0), indices[i], labels[i])
    return labels
end

G: Tensor(Dense(SparseList(Element(false))))
FW: Tensor(Dense(SparseList(Element(false))))
BW: Tensor(Dense(SparseList(Element(false))))
labels: Tensor(Dense(Element(0)))
indices: Tensor(Dense(Element(0)))
forward: Tensor(Dense(Element(0)))
backward: Tensor(Dense(Element(0)))
candidate: Tensor(Dense(Element(9223372036854775807)))
next_label: Tensor(Dense(Element(0)))
active: Tensor(SparseByteMap(Element(false)))
assigned: Tensor(Dense(Element(false)))
has_out: Tensor(Dense(Element(false)))
has_in: Tensor(Dense(Element(false)))
vertex: Scalar(0)
edges: Scalar(0)
changed: Scalar(false)
"""
