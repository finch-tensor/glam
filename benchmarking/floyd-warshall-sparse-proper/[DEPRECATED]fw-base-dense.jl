using Finch

function fw_base_dense(edges, print_as_size=false)
    (n, m) = size(edges)
    @assert n == m

    dists_prev = Tensor(Dense(Dense(Element(Inf))), edges)
    dists = Tensor(Dense(Dense(Element(Inf))), n, n)
    any_active = Scalar(false)
    active_cnt = Scalar(0)

    for t in 1:n
        if print_as_size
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

        @finch begin
            for j = _
                for i = _
                    dists[i,j] = dists_prev[i,j]
                end
            end
        end
        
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
        if !any_active[]
            break
        end

        dists_prev, dists = dists, dists_prev
    end

    return dists
end