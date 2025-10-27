using Finch

function fw_as_2d(edges, print_as_size=false)
    (n, m) = size(edges)
    @assert n == m

    dists_prev = Tensor(Dense(Dense(Element(Inf))), edges)
    dists = Tensor(Dense(Dense(Element(Inf))), n, n)

    active = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)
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
            for j = _
                for i = _
                    if active[i,j]
                        dists[i,j] = dists_prev[i,j]
                    end
                end
            end
        end

        if print_as_size
            println("\n\n[FW-2D-Sparse | t=$t] Graph Density: $(sum(active)/(n*n))")

            for i in 1:n
                for j in 1:n
                    print("$(Int(active[i,j]))  ")
                end
                print("         ")
                for j in 1:n
                    print("$(dists[i,j])  ")
                end
                print("         ")
                for j in 1:n
                    if active[i,j]
                        print("$(dists[i,j])  ")
                    else
                        print("---  ")
                    end
                end
                print("\n")
            end
        end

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