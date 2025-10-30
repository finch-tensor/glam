using Finch

function fw_as_sparse_int(edges, print_as_size=false)
    (n, m) = size(edges)
    @assert n == m

    dists_prev = Tensor(Dense(SparseByteMap(Element(Inf))), edges)
    dists_masked = Tensor(Dense(SparseByteMap(Element(Inf))), n,n)
    dists = Tensor(Dense(SparseByteMap(Element(Inf))), n, n)

    active = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_cnt = Scalar(0)
    any_active = Scalar(false)

    @finch begin
        for j = _
            for i = _
                active[i,j] = dists_prev[i,j] < Inf
            end
        end
    end

    for t in 1:n
        @finch begin
            dists_masked .= Inf
            for j = _
                for i = _
                    if active[i,j]
                        dists[i,j] = dists_prev[i,j]
                        dists_masked[i,j] = dists_prev[i,j]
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

            println("[FW-AS-Sparse | t=$t] [Graph Density: $(active_cnt[]/(n*n))] [Active Set Density: $(sum(active)/(n*n))]")
        end

        @finch begin
            for j = _
                for k = _
                    for i = _
                        dists[i,j] <<min>>= dists_masked[i,k] + dists_prev[k,j]
                    end
                end
            end
        end

        @finch begin
            for j = _
                for k = _
                    for i = _
                        dists[i,j] <<min>>= dists_prev[i,k] + dists_masked[k,j]
                    end
                end
            end
        end
        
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

        if !any_active[]
            break
        end

        active, active_next = active_next, active
        dists_prev, dists = dists, dists_prev
    end

    return dists
end