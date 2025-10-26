using Finch

function fw_as_1d(edges, print_as_size=false)
    (n, m) = size(edges)
    @assert n == m

    dists_prev = Tensor(Dense(Dense(Element(Inf))), edges)
    dists = Tensor(Dense(Dense(Element(Inf))), n, n)

    # 1D active set to indicate that an incoming edge to a node
    # has changed
    active = Tensor(SparseByteMap(Pattern()), n)
    active_next = Tensor(SparseByteMap(Pattern()), n)

    active_cnt = Scalar(0)
    any_active = Scalar(false)

    @finch begin
        for i = _
            active[i] = true
        end
    end

    for t in 1:n
        if print_as_size
            @finch begin
                active_cnt .= 0
                for j = _
                    for k = _
                        active_cnt[] += active[j] || active[k]
                    end
                end
            end

            println("[FW-1D | t=$t] Active Computation: $(active_cnt[]*n)")
        end

        @finch begin
            for j = _
                if active[j]
                    for i = _
                        dists[i,j] = dists_prev[i,j]
                    end
                end
            end
        end
        
        @finch begin
            for j = _
                for k = _
                    if active[j] || active[k]
                        for i = _
                            dists[i,j] <<min>>= (dists_prev[i,k] + dists_prev[k,j])
                        end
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
                        active_next[j] |= is_active
                        any_active[] |= is_active
                    end
                end
            end
        end

        if !any_active[]
            break
        end

        dists_prev, dists = dists, dists_prev
        active, active_next = active_next, active
    end

    return dists
end