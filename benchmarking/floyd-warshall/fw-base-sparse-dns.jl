using Finch

function fw_base_sparse_dns(edges, print_as_size=false)
    (n, m) = size(edges)
    @assert n == m

    dists_prev = Tensor(Dense(SparseByteMap(Element(Inf))), edges)
    dists = Tensor(Dense(SparseByteMap(Element(Inf))), n, n)
    active_cnt = Scalar(0)
    is_active = Scalar(false)
    graph_density = 0
    is_sparse = true

    for t in 1:n

        @finch begin
            active_cnt .= 0
            for j = _
                for k = _
                    active_cnt[] += dists_prev[k,j] < Inf
                end
            end
        end
        graph_density = active_cnt[]/(n*n)

        if is_sparse && graph_density > 0.01
            is_sparse = false

            dists = Tensor(Dense(Dense(Element(Inf))), n, n)
            dists_new = Tensor(Dense(Dense(Element(Inf))), n, n)
            @finch begin
                for j = _
                    for i = _
                        dists[i,j] = dists_prev[i,j]
                        dists_new[i,j] = dists_prev[i,j]
                    end
                end
            end

            dists_prev = dists_new
        else
            @finch begin
                for j = _
                    for i = _
                        dists[i,j] = dists_prev[i,j]
                    end
                end
            end
        end

        if print_as_size
            @finch begin
                active_cnt .= 0
                for j = _
                    for k = _
                        active_cnt[] += dists_prev[k,j] < Inf
                    end
                end
            end

            println("[FW-Base-Sparse-Dense | t=$t] Graph Density: $(active_cnt[]/(n*n)) [is_sparse: $is_sparse]")
        end
        
        if is_sparse
            @finch begin
                for j = _
                    for k = _
                        for i = _
                            dists[i,j] <<min>>= dists_prev[i,k] + dists_prev[k,j]
                        end
                    end
                end
            end
        else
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
        end

        @finch begin
            is_active .= false
            for i = _
                for j = _
                    is_active[] |= (dists[j,i] != dists_prev[j,i])
                end
            end
        end
        if is_active[] == 0
            break
        end

        dists_prev, dists = dists, dists_prev
    end

    return dists
end