# LAGraph_cdlp_withsort, community detection by label propagation. Each
# vertex starts labeled with its id, and each round takes the most frequent
# label among its in and out neighbors, the least one on ties, until no label
# changes or after itermax rounds. The labels of the neighbors are read with
# min.second, as LAGraph does. On a symmetric graph every count is doubled,
# which keeps the most frequent labels. Vertices without neighbors keep their
# label. Labels are floats, so Inf is the identity of min=.
cdlp_prgm = """
function cdlp(G, itermax)
    GT = transpose(G)
    I = diagonal(size(G, 0))
    ids = Tensor(size(G, 0))
    labels = Tensor(size(G, 0))
    new_labels = Tensor(size(G, 0))
    out_labels = Tensor(size(G, 0), size(G, 1))
    in_labels = Tensor(size(G, 0), size(G, 1))
    counts = Tensor(size(G, 0), size(G, 0))
    max_count = Tensor(size(G, 0))
    mode = Tensor(size(G, 0))

    ids[j] min= secondi(I[i, j], I[i, j])
    labels[i] = ids[i]
    it[] = 0
    while it[] < itermax[]
        # The labels of the out and in neighbors of each vertex
        out_labels[i, j] = second(G[i, j], labels[j])
        in_labels[i, j] = second(GT[i, j], labels[j])

        # counts[i, l] is the number of neighbors of i labeled l
        counts[i, l] += (out_labels[i, j] == ids[l]) + (in_labels[i, j] == ids[l])
        max_count[i] max= counts[i, l]
        mode[i] argmin= where(counts[i, l] == max_count[i], 0.0, 1.0)
        new_labels[i] = where(max_count[i] > 0, mode[i], labels[i])

        changed[] or= new_labels[i] != labels[i]
        labels[i] = new_labels[i]
        it[] = it[] + 1
        if not changed[]
            break
        end
    end
    return labels
end

G: Tensor(Dense(SparseList(Element(false))))
GT: Tensor(Dense(SparseList(Element(false))))
I: Tensor(Dense(SparseList(Element(false))))
itermax: Scalar(0)
ids: Tensor(Dense(Element(Inf)))
labels: Tensor(Dense(Element(Inf)))
new_labels: Tensor(Dense(Element(Inf)))
out_labels: Tensor(Dense(SparseList(Element(-1.0))))
in_labels: Tensor(Dense(SparseList(Element(-1.0))))
counts: Tensor(Dense(Dense(Element(0.0))))
max_count: Tensor(Dense(Element(-Inf)))
mode: Tensor(Dense(Element(-1)))
it: Scalar(0)
changed: Scalar(false)
"""
