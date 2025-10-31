# this didnt work out it gave bad results in all cases
using Finch

function fw_as_sparse_dns_dualdense_opt(edges, print_as_size=false)
    (n, m) = size(edges)
    @assert n == m

    dists_prev = Tensor(Dense(SparseByteMap(Element(Inf))), edges)
    dists = Tensor(Dense(SparseByteMap(Element(Inf))), n, n)

    active = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_cnt = Scalar(0)
    any_active = Scalar(false)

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
        @finch begin
            active_cnt .= 0
            for j = _
                for k = _
                    active_cnt[] += dists_prev[k,j] < Inf
                end
            end
        end

        graph_density = active_cnt[]/(n*n)

         # Switch to dense
        if is_sparse && graph_density > 0.08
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
                        if active[k,j]
                            for i = _
                                dists[i,j] <<min>>= dists_prev[i,k] + dists_prev[k,j]
                            end
                        end
                    end
                end
            end

            # @finch mode=:fast begin
            #     for k = _
            #         for i = _
            #             if active[i,k]
            #                 for j = _
            #                     dists[i,j] <<min>>= dists_prev[i,k] + dists_prev[k,j]
            #                 end
            #             end
            #         end
            #     end
            # end

            # @finch begin
            #     for j = _
            #         for k = _
            #             if dists_prev[k,j] < Inf
            #                 for i = _
            #                     if active[i,k]
            #                         dists[i,j] <<min>>= dists_prev[i,k] + dists_prev[k,j]
            #                     end
            #                 end
            #             end
            #         end
            #     end
            # end

            # @finch begin
            #     for j = _
            #         for k = _
            #             if dists_prev[k,j] < Inf
            #                 for i = _
            #                     if active[k,j] || active[i,k]
            #                         dists[i,j] <<min>>= dists_prev[i,k] + dists_prev[k,j]
            #                     end
            #                 end
            #             end
            #         end
            #     end
            # end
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