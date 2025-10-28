using Finch

function fw_as_2d_sparse(edges, print_as_size=false)
    (n, m) = size(edges)
    @assert n == m

    dists_prev = Tensor(Dense(SparseByteMap(Element(Inf))), edges)
    dists = Tensor(Dense(SparseByteMap(Element(Inf))), n, n)

    active = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_dns_2d = Tensor(Dense(Dense(Element(false))), n, n)
    active_dns_2d_next = Tensor(Dense(Dense(Element(false))), n, n)

    active_dns = Tensor(Dense(Element(false)), n)
    active_dns_next = Tensor(Dense(Element(false)), n)

    any_active = Scalar(false)
    graph_density = 0
    is_sparse = true

    @finch begin
        for j = _
            active_dns[j] = true
            for i = _
                active[i,j] = dists_prev[i,j] < Inf
            end
        end
    end

    for t in 1:n
        graph_density = sum(active)/(n*n)

        # Switch to dense
        if is_sparse && graph_density < 0.1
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

        elseif !is_sparse

            @finch begin
                for j = _
                    if active_dns[j]
                        for i = _
                            dists[i,j] = dists_prev[i,j]
                        end
                    end
                end
            end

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
            println("\n\n[FW-2D-Sparse | t=$t] Graph Density: $(graph_density)")

            # for i in 1:n
            #     for j in 1:n
            #         print("$(Int(active[i,j]))  ")
            #     end
            #     print("         ")
            #     for j in 1:n
            #         print("$(dists[i,j])  ")
            #     end
            #     print("         ")
            #     for j in 1:n
            #         if active[i,j]
            #             print("$(dists[i,j])  ")
            #         else
            #             print("---  ")
            #         end
            #     end
            #     print("\n")
            # end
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
                        if dists_prev[k,j] < Inf && (active_dns_2d[k,j] || active_dns[k])
                            for i = _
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
            active_dns_next .= false
            active_dns_2d_next .= false
            for j = _
                for i = _
                    let is_active = (dists[i,j] != dists_prev[i,j])
                        active_next[i,j] = is_active
                        active_dns_2d_next[i,j] = is_active
                        active_dns_next[j] |= is_active
                        any_active[] |= is_active
                    end
                end
            end
        end

        if !any_active[]
            break
        end

        active, active_next = active_next, active
        active_dns, active_dns_next = active_dns_next, active_dns
        active_dns_2d, active_dns_2d_next = active_dns_2d_next, active_dns_2d
        dists_prev, dists = dists, dists_prev
    end

    return dists
end