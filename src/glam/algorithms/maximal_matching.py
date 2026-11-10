# Maximal matching, as LAGraph_MaximalMatching computes it from the incidence
# matrix E of an undirected graph (E[v, e] is the weight of edge e at each of
# its two nodes v, nodes by rows and edges by columns). Every edge's degree
# is the sum of the degrees of its nodes, and its weight that of its column (summed over its two equal entries, halved).
# Each round, every candidate edge scores its random seed divided by its
# degree (times its weight for heavy matching, matching_type 1, and divided by
# it for light matching, 2, else random, 0). An edge whose score is at least
# that of every candidate edge sharing a node with it (max_neighbor, the max
# over its nodes of the max over their edges, itself included) is a new
# member. The maxes are max-plus products with E0 (and its transpose), 0.0 on
# every entry of E and -Inf elsewhere, and scores are -Inf off the candidates.
# If no node has two new members, the new members join the matching,
# and they and the edges sharing a node with them stop being candidates.
#
# glam has no random number generator, so the caller passes the initial seeds
# (seed, positive Int64 below 2^31, one per edge), and each round advances them
# with the LCG seed = (seed * 1103515245 + 12345) % 2^31 rather than LAGraph's
# xorshift. A round in which two new members share a node (tied scores) is
# discarded and only advances the seeds, where LAGraph reseeds from seed + the
# number of failures. E_t, which LAGraph takes as an input, is transpose(E).
# Returns matching, true on the edges of the matching.
maximal_matching_prgm = """
function maximal_matching(E, seed, matching_type)
    Eb = Tensor(size(E, 0), size(E, 1))
    E0 = Tensor(size(E, 0), size(E, 1))
    node_degree = Tensor(size(E, 0))
    degree = Tensor(size(E, 1))
    weight = Tensor(size(E, 1))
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
    E_t = transpose(E)
    node_degree[v] += Eb[v, e]
    degree[e] += Eb_t[e, v] * node_degree[v]
    weight[e] += E_t[e, v] / 2.0
    candidates[e] = true
    s[e] = seed[e]
    ncandidates[] = size(E, 1)
    while ncandidates[] > 0
        score[e] = where(candidates[e], s[e] / degree[e], -Inf)
        score[e] = where(matching_type[] == 1, score[e] * weight[e], where(matching_type[] == 2, score[e] / weight[e], score[e]))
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
E_t: Tensor(Dense(SparseList(Element(0.0))))
Eb: Tensor(Dense(SparseList(Element(false))))
Eb_t: Tensor(Dense(SparseList(Element(false))))
E0: Tensor(Dense(SparseList(Element(-Inf))))
E0_t: Tensor(Dense(SparseList(Element(-Inf))))
seed: Tensor(Dense(Element(0)))
matching_type: Scalar(0)
node_degree: Tensor(Dense(Element(0.0)))
degree: Tensor(Dense(Element(0.0)))
weight: Tensor(Dense(Element(0.0)))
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
