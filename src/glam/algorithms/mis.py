# LAGraph_MaximalIndependentSet (Luby). G is symmetric without self edges and
# R holds a distinct positive random score per vertex. LAGraph draws new
# scores every round, and on a round that adds nothing, which ties of scaled
# scores can cause, draws new ones. Here R is fixed, and the round after one
# that adds nothing uses R without scaling. Vertices without neighbors join the
# set at once. A candidate joins when its score, scaled by its degree, beats
# every candidate neighbor's (max.second), and its neighbors stop being
# candidates.
mis_prgm = """
function mis(G, R)
    deg = out_degree(G)
    candidates = Tensor(size(G, 0))
    iset = Tensor(size(G, 0))
    score = Tensor(size(G, 0))
    neighbor_max = Tensor(size(G, 0))
    new_members = Tensor(size(G, 0))
    new_neighbors = Tensor(size(G, 0))

    iset[i] = deg[i] == 0
    candidates[i] = deg[i] > 0
    ncandidates[] += candidates[i]
    stalled[] = false
    while ncandidates[] > 0
        score[i] = where(candidates[i], where(stalled[], R[i], R[i] / deg[i]), -Inf)
        neighbor_max[i] max= second(G[i, j], score[j])
        new_members[i] = candidates[i] and (score[i] > neighbor_max[i])
        iset[i] = iset[i] or new_members[i]
        new_neighbors[i] or= G[i, j] and new_members[j]
        candidates[i] = candidates[i] and not (new_members[i] or new_neighbors[i])
        previous[] = ncandidates[]
        ncandidates[] += candidates[i]
        stalled[] = ncandidates[] == previous[]
    end
    return iset
end

G: Tensor(Dense(SparseList(Element(false))))
R: Tensor(Dense(Element(0.0)))
deg: Tensor(Dense(Element(0)))
candidates: Tensor(Dense(Element(false)))
iset: Tensor(Dense(Element(false)))
score: Tensor(Dense(Element(-Inf)))
neighbor_max: Tensor(Dense(Element(-Inf)))
new_members: Tensor(Dense(Element(false)))
new_neighbors: Tensor(Dense(Element(false)))
ncandidates: Scalar(0)
previous: Scalar(0)
stalled: Scalar(false)
"""
