maximal_matching_prgm = """
function maximal_matching(E, seed)
    Eb = Tensor(size(E, 0), size(E, 1))
    E0 = Tensor(size(E, 0), size(E, 1))
    node_degree = Tensor(size(E, 0))
    degree = Tensor(size(E, 1))
    candidates = Tensor(size(E, 1))
    matching = Tensor(size(E, 1))
    s = Tensor(size(E, 1))
    score = Tensor(size(E, 1))
    max_node_neighbor = Tensor(size(E, 0))
    max_neighbor = Tensor(size(E, 1))
    new_members = Tensor(size(E, 1))
    new_members_node_degree = Tensor(size(E, 0))
    new_members_nodes = Tensor(size(E, 0))
    new_neighbors = Tensor(size(E, 1))

    Eb[v, e] = E[v, e] != 0.0
    Eb_t = transpose(Eb)
    E0[v, e] = where(E[v, e] != 0.0, 0.0, -Inf)
    E0_t = transpose(E0)
    node_degree[v] += Eb[v, e]
    degree[e] += Eb_t[e, v] * node_degree[v]
    candidates[e] = true
    s[e] = seed[e]
    ncandidates[] = size(E, 1)
    while ncandidates[] > 0
        score[e] = where(candidates[e], s[e] / degree[e], -Inf)
        max_node_neighbor[v] max= E0[v, e] + score[e]
        max_neighbor[e] max= E0_t[e, v] + max_node_neighbor[v]
        new_members[e] = candidates[e] and (score[e] >= max_neighbor[e])
        new_members_node_degree[v] += Eb[v, e] and new_members[e]
        nconflicts[] += new_members_node_degree[v] > 1
        if nconflicts[] == 0
            matching[e] = matching[e] or new_members[e]
            new_members_nodes[v] or= Eb[v, e] and new_members[e]
            new_neighbors[e] or= Eb_t[e, v] and new_members_nodes[v]
            candidates[e] = candidates[e] and (not new_neighbors[e])
            ncandidates[] += candidates[e]
        end
        s[e] = (s[e] * 1103515245 + 12345) % 2147483648
    end
    return matching
end

E: Tensor(Dense(SparseList(Element(0.0))))
Eb: Tensor(Dense(SparseList(Element(false))))
Eb_t: Tensor(Dense(SparseList(Element(false))))
E0: Tensor(Dense(SparseList(Element(-Inf))))
E0_t: Tensor(Dense(SparseList(Element(-Inf))))
seed: Tensor(Dense(Element(0)))
node_degree: Tensor(Dense(Element(0.0)))
degree: Tensor(Dense(Element(0.0)))
candidates: Tensor(Dense(Element(false))) | Tensor(SparseByteMap(Element(false)))
matching: Tensor(Dense(Element(false)))
s: Tensor(Dense(Element(0)))
score: Tensor(Dense(Element(-Inf))) | Tensor(SparseByteMap(Element(-Inf)))
max_node_neighbor: Tensor(Dense(Element(-Inf)))
max_neighbor: Tensor(Dense(Element(-Inf)))
new_members: Tensor(SparseByteMap(Element(false))) | Tensor(Dense(Element(false)))
new_members_node_degree: Tensor(Dense(Element(0)))
new_members_nodes: Tensor(SparseByteMap(Element(false))) | Tensor(Dense(Element(false)))
new_neighbors: Tensor(SparseByteMap(Element(false))) | Tensor(Dense(Element(false)))
ncandidates: Scalar(0)
nconflicts: Scalar(0)
"""
