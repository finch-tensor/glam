# Rich club coefficient, as LAGraph_RichClubCoefficient computes it on an
# undirected graph G with no self edges: for every k in 0 .. maxdeg - 1, with
# N_k the nodes of degree greater than k and E_k the edges between them,
#     rcc[k] = 2 E_k / (N_k (N_k - 1)),
# and 0 where N_k <= 1. LAGraph returns a sparse vector holding rcc only at
# the degrees which occur (the value of every other k is at the next entry);
# this returns every k densely, with the same values.
#
# LAGraph sorts the edges by the smaller degree of their ends and takes
# cumulative sums, which glam cannot express (it has no sort, and cannot
# index a tensor by a value). Instead the rich club is peeled one degree at a
# time, as in kcore_all: going from k - 1 to k removes the frontier F of the
# nodes of degree k from the club R, and the directed edge count E2 = 2 E_k
# loses every edge from F into R, counted from both ends, less those within F,
# counted twice:
#     E2 -= 2 * sum F[i] G[i, j] R[j] - sum F[i] G[i, j] F[j].
# Each step reads G only at the rows of F, the shape of a BFS step. The max
# reduction into a scalar starts from the least Int64, so that scalar (top)
# is declared with it as its fill, Finch requires.
rich_club_coefficient_prgm = """
function rich_club_coefficient(G)
    nG0 = size(G, 0)
    deg = Tensor(nG0)
    R = Tensor(nG0)
    F = Tensor(nG0)

    deg[i] += G[i, j]
    top[] max= deg[i]
    maxdeg[] = top[]
    rcc = Tensor(maxdeg)
    R[i] = deg[i] > 0
    N[] += R[i]
    E2[] += G[i, j] and R[i] and R[j]
    k[] = 0
    while (k[] < maxdeg[])
        rcc[k[]] = where(N[] > 1, E2[] / (N[] * (N[] - 1.0)), 0.0)
        k[] = k[] + 1
        F[i] = deg[i] == k[]
        out_edges[] += F[i] and G[i, j] and R[j]
        in_edges[] += F[i] and G[i, j] and F[j]
        removed[] += F[i]
        R[i] = R[i] and (not F[i])
        N[] = N[] - removed[]
        E2[] = E2[] - (2 * out_edges[] - in_edges[])
    end
    return rcc
end

G: Tensor(Dense(SparseList(Element(false))))
deg: Tensor(Dense(Element(0)))
R: Tensor(Dense(Element(false))) | Tensor(SparseByteMap(Element(false)))
F: Tensor(SparseByteMap(Element(false))) | Tensor(Dense(Element(false)))
rcc: Tensor(Dense(Element(0.0)))
top: Scalar(-9223372036854775808)
maxdeg: Scalar(0)
N: Scalar(0)
E2: Scalar(0)
k: Scalar(0)
out_edges: Scalar(0)
in_edges: Scalar(0)
removed: Scalar(0)
nG0: Scalar(0)
"""
