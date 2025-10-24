using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

# total: O(n^3) + (k+2)*O(n^2) + k*(O(n^2)*O(n(A)) + O(n(A)))

function fw_as_1_5d_finch_kernel(edges)
    (n, m) = size(edges)
    @assert n == m

    dists_prev = Tensor(Dense(Dense(Element(Inf))), edges)
    dists = Tensor(Dense(Dense(Element(Inf))), n, n)

    active = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_mid = Tensor(SparseByteMap(Pattern()), n)
    active_mid_next = Tensor(SparseByteMap(Pattern()), n)
    any_active = Scalar(false)
    active_cnt = Scalar(0)

    # [Complexity Analysis] O(n^2)
    @finch begin
        for j = _
            active_mid[j] = true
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
                    active_cnt[] += (active[k,j] || active_mid[k])
                end
            end
        end

        println("[t=$t] Active count: $(active_cnt[]*n)")

        # [Complexity Analysis] 1st iteration O(n^2) + Kiterations O(1)
        @finch begin
            for j = _
                if active_mid[j]
                    for i = _
                        dists[i,j] = dists_prev[i,j]
                    end
                end
            end
        end
        
        # [Complexity Analysis] 1st iteration O(n^3) + Kiterations O(n^2)
        @finch begin
            for j = _
                for k = _
                    # Its important to have the dist_prev check here because otherwise active_mid will start
                    # doing some unnecessary computations over edges with Inf distances.
                    if  active[k,j] || active_mid[k]
                        for i = _
                            dists[i,j] <<min>>= dists_prev[i,k] + dists_prev[k,j]
                        end
                    end
                end
            end
        end

        # [Complexity Analysis] Kiterations O(n^2)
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