# Maximal independent set (Luby), as LAGraph_MaximalIndependentSet computes it
# on a symmetric graph without self-edges. Nodes of degree 0 join the set at
# once, and the others are candidates. Each round, every candidate scores its
# random seed divided by its degree, joins the set if its score beats every
# candidate neighbor's (neighbor_max = max-times of G with the scores, which
# are 0 off the candidates), and the new members and their neighbors stop
# being candidates.
#
# glam has no random number generator, so the caller passes the initial seeds
# (seed, positive Int64 below 2^31), and each round advances them with the
# LCG seed = (seed * 1103515245 + 12345) % 2^31 rather than LAGraph's
# xorshift (LAGraph_Random_Next). As in LAGraph, a round in which two adjacent
# candidates tie selects neither, and the next seeds break the tie. The
# ignore_node argument of LAGraph is not taken (see coloring_mis.py for the
# masked form). Returns iset, true on the members of the set.
maximal_independent_set_prgm = """
function maximal_independent_set(G, seed)
    nG0 = size(G, 0)
    nG1 = size(G, 1)
    degree = Tensor(nG0)
    candidates = Tensor(nG0)
    iset = Tensor(nG0)
    s = Tensor(nG0)
    score = Tensor(nG0)
    neighbor_max = Tensor(nG0)
    G0 = Tensor(nG0, nG1)
    new_members = Tensor(nG0)
    new_neighbors = Tensor(nG0)

    degree[i] += G[i, j]
    G0[i, j] = where(G[i, j], 0.0, -Inf)
    candidates[i] = degree[i] > 0.0
    iset[i] = degree[i] == 0.0
    s[i] = seed[i]
    ncandidates[] += candidates[i]
    while (ncandidates[] > 0)
        score[i] = where(candidates[i], s[i] / degree[i], -Inf)
        neighbor_max[i] max= G0[i, j] + score[j]
        new_members[i] = candidates[i] and (score[i] > neighbor_max[i])
        iset[i] = iset[i] or new_members[i]
        new_neighbors[j] or= new_members[i] and G[i, j]
        candidates[i] = candidates[i] and (not new_members[i]) and (not new_neighbors[i])
        ncandidates[] += candidates[i]
        s[i] = (s[i] * 1103515245 + 12345) % 2147483648
    end
    return iset
end

G: Tensor(Dense(SparseList(Element(false))))
G0: Tensor(Dense(SparseList(Element(-Inf))))
seed: Tensor(Dense(Element(0)))
degree: Tensor(Dense(Element(0.0)))
candidates: Tensor(Dense(Element(false))) | Tensor(SparseByteMap(Element(false)))
iset: Tensor(Dense(Element(false)))
s: Tensor(Dense(Element(0)))
score: Tensor(Dense(Element(-Inf))) | Tensor(SparseByteMap(Element(-Inf)))
neighbor_max: Tensor(Dense(Element(-Inf)))
new_members: Tensor(SparseByteMap(Element(false))) | Tensor(Dense(Element(false)))
new_neighbors: Tensor(Dense(Element(false)))
ncandidates: Scalar(0)
nG0: Scalar(0)
nG1: Scalar(0)
"""
