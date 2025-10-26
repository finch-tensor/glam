using Finch

function fw_as_1_5d(edges, print_as_size=false)
    (n, m) = size(edges)
    @assert n == m

    dists_prev = Tensor(Dense(Dense(Element(Inf))), edges)
    dists = Tensor(Dense(Dense(Element(Inf))), n, n)

    # 2D active set to indicate that an edge has changed
    active = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)

    # 1D active set to indicate that an incoming edge to a node
    # has changed
    active_mid = Tensor(SparseByteMap(Pattern()), n)
    active_mid_next = Tensor(SparseByteMap(Pattern()), n)

    any_active = Scalar(false)
    active_cnt = Scalar(0)

    @finch begin
        for j = _
            active_mid[j] = true
            for i = _
                active[i,j] = true
            end
        end
    end

    for t in 1:n

        # Conditionally print the size of the active set, useful for understanding
        # performance
        if print_as_size
            @finch begin
                active_cnt .= 0
                for j = _
                    for k = _
                        active_cnt[] += (active[k,j] || active_mid[k])
                    end
                end
            end

            println("[FW-1.5D | t=$t] Active Computation: $(active_cnt[]*n)")
        end

        @finch begin
            for j = _
                if active_mid[j]
                    for i = _
                        dists[i,j] = dists_prev[i,j]
                    end
                end
            end
        end

        @finch begin
            for j = _
                for k = _
                    if  active[k,j] || active_mid[k]
                        for i = _
                            dists[i,j] <<min>>= dists_prev[i,k] + dists_prev[k,j]
                        end
                    end
                end
            end
        end

        @finch begin
            any_active .= false
            active_next .= false
            active_mid_next .= false
            for j = _
                for i = _
                    let is_active = (dists[i,j] != dists_prev[i,j])
                        active_next[i,j] = is_active
                        active_mid_next[j] |= is_active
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
        active_mid, active_mid_next = active_mid_next, active_mid
    end

    return dists
end