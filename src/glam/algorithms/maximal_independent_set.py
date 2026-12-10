maximal_independent_set_prgm = """
function maximal_independent_set(G, seed)
    nG0 = size(G, 0)
    nG1 = size(G, 1)
    degree = Tensor(nG0)
    candidates = Tensor(nG0)
    iset = Tensor(nG0)
    score = Tensor(nG0)
    neighbor_max = Tensor(nG0)
    new_members = Tensor(nG0)
    new_neighbors = Tensor(nG0)

    degree[i] += G[i, j]
    candidates[i] = degree[i] > 0.0
    iset[i] = degree[i] == 0.0
    s = arange(nG0)
    s[i] = splitmix64(s[i] + seed[])
    ncandidates[] += candidates[i]
    while (ncandidates[] > 0)
        score[i] = where(candidates[i], udiv(s[i], degree[i]), 0.0)
        neighbor_max[i] max= second(G[i, j], score[j])
        new_members[i] = candidates[i] and (score[i] > neighbor_max[i])
        iset[i] = iset[i] or new_members[i]
        new_neighbors[j] or= new_members[i] and G[i, j]
        candidates[i] = candidates[i] and (not new_members[i]) and (not new_neighbors[i])
        ncandidates[] += candidates[i]
        s[i] = xorshift64(s[i])
    end
    return iset
end

G: Tensor(Dense(SparseList(Element(false))))
seed: Scalar(0)
degree: Tensor(Dense(Element(0.0)))
candidates: Tensor(Dense(Element(false))) | Tensor(SparseByteMap(Element(false)))
iset: Tensor(Dense(Element(false)))
s: Tensor(Dense(Element(0)))
score: Tensor(Dense(Element(0.0))) | Tensor(SparseByteMap(Element(0.0)))
neighbor_max: Tensor(Dense(Element(-Inf)))
new_members: Tensor(SparseByteMap(Element(false))) | Tensor(Dense(Element(false)))
new_neighbors: Tensor(Dense(Element(false)))
ncandidates: Scalar(0)
nG0: Scalar(0)
nG1: Scalar(0)
"""
