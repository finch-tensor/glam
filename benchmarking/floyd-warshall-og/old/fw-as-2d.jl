using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

function fw_as_2d_finch_kernel(edges)
    (n, m) = size(edges)
    @assert n == m

    dists_prev = Tensor(Dense(Dense(Element(Inf))), edges)
    dists = Tensor(Dense(Dense(Element(Inf))), n, n)

    active = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_cnt = Scalar(0)
    any_active = Scalar(false)

    # [Complexity Analysis] O(n^2)
    @finch begin
        for j = _
            for i = _
                active[i,j] = true
            end
        end
    end

    for t in 1:n
        @finch begin
            active_cnt .= 0
            for j = _
                for k = _
                    active_cnt[] += active[k,j]*2
                end
            end
        end

        println("[t=$t] Active count: $(active_cnt[]*n)")

        # [Complexity Analysis] 1st iteration O(n^2) + Kiterations O(1)
        @finch begin
            for j = _
                for i = _
                    dists[i,j] = dists_prev[i,j]
                end
            end
        end
        
        # [Complexity Analysis] 1st iteration O(n^3) + Kiterations O(n^2)
        @finch mode=:fast begin
            for j = _
                for k = _
                    # Its important to have the dist_prev check here because otherwise active_mid will start
                    # doing some unnecessary computations over edges with Inf distances.
                    if  active[k,j]
                        for i = _
                            dists[i,j] <<min>>= dists_prev[i,k] + dists_prev[k,j]
                            dists[k,i] <<min>>= dists_prev[k,j] + dists_prev[j,i]
                        end
                    end
                end
            end
        end

        # [Complexity Analysis] Kiterations O(n^2)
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

        dists_prev, dists = dists, dists_prev
        active, active_next = active_next, active
    end

    return dists
end