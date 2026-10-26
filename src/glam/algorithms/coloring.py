# LAGraph_coloring_independent_set. G is symmetric without self edges and W
# holds a distinct positive random weight per vertex, drawn once as LAGraph
# does. Each round takes color c for the uncolored vertices whose weight beats
# every neighbor's (max.second), and colored vertices drop to weight 0, which
# is not stored and so leaves the max. Colors start at 1. Unlike LAGraph,
# which fails on them, vertices without neighbors take color 1.
coloring_prgm = """
function coloring(G, W)
    weight = Tensor(size(G, 0))
    color = Tensor(size(G, 0))
    max_weight = Tensor(size(G, 0))
    in_subset = Tensor(size(G, 0))

    weight[i] = W[i]
    c[] = 1
    while true
        max_weight[i] max= second(G[i, j], weight[j])
        in_subset[i] = (color[i] == 0) and (weight[i] > max_weight[i])
        nsubset[] += in_subset[i]
        if nsubset[] == 0
            break
        end
        color[i] = where(in_subset[i], c[], color[i])
        weight[i] = where(in_subset[i], 0.0, weight[i])
        c[] = c[] + 1
    end
    num_colors[] = c[] - 1
    return color, num_colors
end

G: Tensor(Dense(SparseList(Element(false))))
W: Tensor(Dense(Element(0.0)))
weight: Tensor(Dense(Element(0.0)))
color: Tensor(Dense(Element(0)))
max_weight: Tensor(Dense(Element(-Inf)))
in_subset: Tensor(Dense(Element(false)))
c: Scalar(0)
nsubset: Scalar(0)
num_colors: Scalar(0)
"""
