using Finch

function fw_base_sparse(edges, is_debug=false)
    """
        Base implementation of Floyd-Warshall using Finch Notation. This implementation
        treats the distance matrix as a Dense(SparseByteMap()).
    """
    (n, m) = size(edges)
    @assert n == m

    dists_prev = Tensor(Dense(SparseByteMap(Element(Inf))), edges)
    dists = Tensor(Dense(SparseByteMap(Element(Inf))), n, n)
    active_cnt = Scalar(0)
    any_active = Scalar(false)

    for t in 1:n
        if is_debug
            @finch begin
                active_cnt .= 0
                for j = _
                    for k = _
                        active_cnt[] += dists_prev[k,j] < Inf
                    end
                end
            end

            println("[FW-Base-Sparse | t=$t] Graph Density: $(active_cnt[]/(n*n))")
        end

        # Step 1: Update the current dist vector to match the dist vector from the
        # previous iteration.
        @finch begin
            for j = _
                for i = _
                    dists[i,j] = dists_prev[i,j]
                end
            end
        end
        
        # Step 2: Run the Floyd Warshall loops to identify minimum shortest paths
        @finch begin
            for j = _
                for k = _
                    if dists_prev[k,j] < Inf
                        for i = _
                            dists[i,j] <<min>>= dists_prev[i,k] + dists_prev[k,j]
                        end
                    end
                end
            end
        end

        @finch begin
            any_active .= false
            for i = _
                for j = _
                    any_active[] |= (dists[j,i] != dists_prev[j,i])
                end
            end
        end

        # Step 3: Early stop if the minimum shortest paths have not changed since the
        # previous iteration.
        if !any_active[]
            break
        end

        dists_prev, dists = dists, dists_prev
    end

    return dists
end