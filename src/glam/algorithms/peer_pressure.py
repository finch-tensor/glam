# LAGr_PeerPressureClustering. Each vertex starts in its own cluster, and each
# round every vertex j moves to the cluster c with the most weight into j,
# T[c, j], the least c on ties (max, then min.secondi). Rounds stop once the
# fraction of vertices that moved is at most thresh, or after max_iter + 1
# rounds. make_undirected adds the transpose of A, where an edge in both
# directions becomes 1.0 as with LAGraph's ONEB, every vertex gets a self edge
# of 1.0, and normalize divides each row by its sum. LAGraph truncates that sum
# to an integer, which only differs for weights that are not integers. The
# cluster of each vertex is kept as a label rather than as LAGraph's matrix C.
# S is updated in place under masks, which Finch only supports for dense
# levels, so it is dense.
peer_pressure_prgm = """
function peer_pressure(A, normalize, make_undirected, thresh, max_iter)
    AT = transpose(A)
    I = diagonal(size(A, 0))
    ids = Tensor(size(A, 0))
    ones = Tensor(size(A, 0))
    S = Tensor(size(A, 0), size(A, 1))
    out_degree = Tensor(size(A, 0))
    labels = Tensor(size(A, 0))
    new_labels = Tensor(size(A, 0))
    T = Tensor(size(A, 0), size(A, 1))
    max_votes = Tensor(size(A, 1))
    E = Tensor(size(A, 0), size(A, 1))

    ids[j] min= secondi(I[i, j], I[i, j])
    ones[i] = true
    n[] = size(A, 0)

    S[i, j] = A[i, j]
    if make_undirected[]
        S[i, j] = where((A[i, j] != 0.0) and (AT[i, j] != 0.0), 1.0, A[i, j] + AT[i, j])
    end
    S[i, j] = where(I[i, j], 1.0, S[i, j])
    if normalize[]
        out_degree[i] += S[i, j]
        S[i, j] = S[i, j] / out_degree[i]
    end

    labels[i] = ids[i]
    it[] = 0
    while true
        # T[c, j] is the weight into j from the vertices of cluster c
        T[c, j] += where(labels[k] == ids[c], S[k, j], 0.0)
        max_votes[j] max= T[c, j]
        E[c, j] = T[c, j] == max_votes[j]
        new_labels[j] min= secondi(ones[c], E[c, j])

        unchanged[] += labels[i] == new_labels[i]
        moved[] = (n[] - unchanged[]) / n[]
        labels[i] = new_labels[i]
        if moved[] <= thresh[] or it[] > max_iter[]
            break
        end
        it[] = it[] + 1
    end
    return labels
end

A: Tensor(Dense(SparseList(Element(0.0))))
AT: Tensor(Dense(SparseList(Element(0.0))))
I: Tensor(Dense(SparseList(Element(false))))
normalize: Scalar(false)
make_undirected: Scalar(false)
thresh: Scalar(0.0)
max_iter: Scalar(0)
ids: Tensor(Dense(Element(Inf)))
ones: Tensor(Dense(Element(false)))
S: Tensor(Dense(Dense(Element(0.0))))
out_degree: Tensor(Dense(Element(0.0)))
labels: Tensor(Dense(Element(Inf)))
new_labels: Tensor(Dense(Element(Inf)))
T: Tensor(Dense(Dense(Element(0.0))))
max_votes: Tensor(Dense(Element(-Inf)))
E: Tensor(Dense(SparseList(Element(false))))
n: Scalar(0)
it: Scalar(0)
unchanged: Scalar(0)
moved: Scalar(0.0)
"""
