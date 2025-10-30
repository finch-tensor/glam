using Finch

function fw_as_sparse_dns(edges, print_as_size=false)
    (n, m) = size(edges)
    @assert n == m

    dists_prev = Tensor(Dense(SparseByteMap(Element(Inf))), edges)
    dists = Tensor(Dense(SparseByteMap(Element(Inf))), n, n)

    active = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_cnt = Scalar(0)
    graph_density = 0
    is_sparse = true

    @finch begin
        for j = _
            for i = _
                active[i,j] = dists_prev[i,j] < Inf
            end
        end
    end

    for t in 1:n
         # Switch to dense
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
                        if active[i,j]
                            dists[i,j] = dists_prev[i,j]
                        end
                    end
                end
            end

        end

        if print_as_size
            println("[FW-AS-Sparse | t=$t] [is_sparse: $(is_sparse)] [Graph Density: $(graph_density)] [Active Set Density: $(sum(active)/(n*n))]")
        end

        if is_sparse
            @finch begin
                for j = _
                    for k = _
                        for i = _
                            if active[k,j] || active[i,k]
                                dists[i,j] <<min>>= dists_prev[i,k] + dists_prev[k,j]
                            end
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
                                if active[k,j] || active[i,k]
                                    dists[i,j] <<min>>= dists_prev[i,k] + dists_prev[k,j]
                                end
                            end
                        end
                    end
                end
            end
        end
        
        @finch begin
            active_cnt .= 0
            active_next .= false
            for j = _
                for i = _
                    let is_active = (dists[i,j] != dists_prev[i,j])
                        active_next[i,j] = is_active
                        active_cnt[] += is_active
                    end
                end
            end
        end

        if active_cnt[] == 0
            break
        end

        graph_density = active_cnt[]/(n*n)
        active, active_next = active_next, active
        dists_prev, dists = dists, dists_prev
    end

    return dists
end