using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

## maybe we can. do the matmul option with a 1D active set to say if k has changed

function fw_as_max_finch_kernel(edges)
    (n, m) = size(edges)
    @assert n == m

    dists_prev = Tensor(Dense(Dense(Element(Inf))), edges)
    dists = Tensor(Dense(Dense(Element(Inf))), n, n)

    active = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    any_active = Scalar(false)

    for t in 1:n

        @finch begin
            for j = _
                for i = _
                    dists[i,j] = dists_prev[i,j]
                end
            end
        end

        if t < 5
            println("[t=$t] Active count: $(n*n*n)")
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
            println("[t=$t] Active count: $(sum(active)*n)")
            # trying moving for i above the for k
            # mode=:fast
            @finch begin
                for j = _
                    for k = _
                        if active[k,j]
                            for i = _
                                dists[i,j] <<min>>= dists_prev[i,k] + dists_prev[k,j]
                                # dists[k,i] <<min>>= dists_prev[k,j] + dists_prev[j,i]
                            end
                        end
                    end
                end
            end
        end

        if t < 4
            @finch begin
                any_active .= false
                for j = _
                    for i = _
                        any_active[] |= (dists[i,j] != dists_prev[i,j])
                    end
                end
            end

            if !any_active[]
                break
            end
        else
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
        end

        dists_prev, dists = dists, dists_prev
    end

    return dists
end