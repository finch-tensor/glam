# LAGraph_MaximalMatching with random scores. E is the n x e incidence matrix
# of an undirected graph without self edges, whose column k stores the two
# ends of edge k, and R holds a distinct positive random score per edge. LAGraph
# draws new scores every round, while here R is fixed, and the round after one
# that matches nothing, which ties of scaled scores can cause, uses R without
# scaling. An edge's score is otherwise divided by the degrees of its ends. A candidate edge joins the matching when
# its score is the max at both of its ends (max.second from edges to nodes and
# back), and the edges touching a matched node stop being candidates.
maximal_matching_prgm = """
function maximal_matching(E, R)
    E_t = transpose(E)
    node_degree = Tensor(size(E, 0))
    degree = Tensor(size(E, 1))
    candidates = Tensor(size(E, 1))
    score = Tensor(size(E, 1))
    max_node_neighbor = Tensor(size(E, 0))
    max_neighbor = Tensor(size(E, 1))
    new_members = Tensor(size(E, 1))
    matching = Tensor(size(E, 1))
    nodes = Tensor(size(E, 0))
    new_neighbors = Tensor(size(E, 1))

    node_degree[v] += E[v, k] != 0.0
    degree[k] += second(E_t[k, v], node_degree[v])
    candidates[k] = true
    ncandidates[] = size(E, 1)
    stalled[] = false
    while ncandidates[] > 0
        score[k] = where(candidates[k], where(stalled[], R[k], R[k] / degree[k]), -Inf)
        max_node_neighbor[v] max= second(E[v, k], score[k])
        max_neighbor[k] max= second(E_t[k, v], max_node_neighbor[v])
        new_members[k] = candidates[k] and (score[k] >= max_neighbor[k])
        matching[k] = matching[k] or new_members[k]
        nodes[v] or= (E[v, k] != 0.0) and new_members[k]
        new_neighbors[k] or= (E_t[k, v] != 0.0) and nodes[v]
        candidates[k] = candidates[k] and not new_neighbors[k]
        previous[] = ncandidates[]
        ncandidates[] += candidates[k]
        stalled[] = ncandidates[] == previous[]
    end
    return matching
end

E: Tensor(Dense(SparseList(Element(0.0))))
E_t: Tensor(Dense(SparseList(Element(0.0))))
R: Tensor(Dense(Element(0.0)))
node_degree: Tensor(Dense(Element(0)))
degree: Tensor(Dense(Element(0)))
candidates: Tensor(Dense(Element(false)))
score: Tensor(Dense(Element(-Inf)))
max_node_neighbor: Tensor(Dense(Element(-Inf)))
max_neighbor: Tensor(Dense(Element(-Inf)))
new_members: Tensor(Dense(Element(false)))
matching: Tensor(Dense(Element(false)))
nodes: Tensor(Dense(Element(false)))
new_neighbors: Tensor(Dense(Element(false)))
ncandidates: Scalar(0)
previous: Scalar(0)
stalled: Scalar(false)
"""
