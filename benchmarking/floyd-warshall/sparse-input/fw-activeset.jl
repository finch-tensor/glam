using Finch

function fw_activeset(edges, is_debug=false)
    """
        ActiveSet implementation of Floyd-Warshall using Finch Notation. This implementation
        assumes that the graph is sparse in the beginning and then switches to dense if the
        density crosses a certain threshold.
    """
    (n, m) = size(edges)
    @assert n == m

    dists_prev = Tensor(Dense(SparseByteMap(Element(Inf))), edges)
    dists = Tensor(Dense(SparseByteMap(Element(Inf))), n, n)

    active = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_cnt = Scalar(0)
    any_active = Scalar(false)

    # The graph is assumed to be sparse in the beginning
    is_sparse = true
    graph_density = 0
    dense_cutover_thes = 0.08

    # Step 0: Setting the active set to be true wherever there is a
    # non-fill value in the distance matrix.
    @finch begin
        for j = _
            for i = _
                active[i,j] = dists_prev[i,j] < Inf
            end
        end
    end

    for t in 1:n
        # Count the number of non-fill values in the graph. This is used to compute the density
        # of the graph
        @finch begin
            active_cnt .= 0
            for j = _
                for k = _
                    active_cnt[] += dists_prev[k,j] < Inf
                end
            end
        end
        graph_density = active_cnt[]/(n*n)

        # Switch to dense if the density exceeds the threshold (otherwise)
        # Perform Step 1: Update the current dist vector to match the dist 
        # vector from the previous iteration.
        if is_sparse && graph_density > dense_cutover_thes
            is_sparse = false
            dists = Tensor(Dense(Dense(Element(Inf))), dists_prev)
            dists_prev = Tensor(Dense(Dense(Element(Inf))), dists_prev)
        else
            @finch begin
                for j = _
                    for i = _
                        if active[i,j]
                            dists[i,j] = dists_prev[i,j]
                        end
                    end
                end
            end
        end

        if is_debug
            println("[FW-ActiveSet | t=$t] [is_sparse: $(is_sparse)] [Graph Density: $(graph_density)] [Active Set Density: $(sum(active)/(n*n))]")
        end

        # Step 2: Run the Floyd Warshall loops to identify minimum shortest paths
        @finch begin
            for j = _
                for k = _
                    if dists_prev[k,j] < Inf
                        for i = _
                            if active[k,j] || active[i,k]
                                dists[i,j] <<min>>= dists_prev[i,k] + dists_prev[k,j]
                            end
                        end
                    end
                end
            end
        end
        
        # Step 3: Update the active set
        @finch begin
            any_active .= false
            active_next .= false
            for j = _
                for i = _
                    let is_active = (dists[i,j] != dists_prev[i,j])
                        active_next[i,j] = is_active
                        any_active[] |= is_active
                    end
                end
            end
        end

        # Step 4: Early stop if the minimum shortest paths have not changed since the
        # previous iteration.
        if !any_active[]
            break
        end

        active, active_next = active_next, active
        dists_prev, dists = dists, dists_prev
    end

    return dists
end