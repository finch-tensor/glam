using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

function fw_as_nnz_2d_finch_kernel(edges)
    (n, m) = size(edges)
    @assert n == m

    dists_prev = Tensor(Dense(Dense(Element(Inf))), n, n)
    dists = Tensor(Dense(Dense(Element(Inf))), n, n)
    @finch begin
        for j = _ 
            for i = _
                dists_prev[i,j] = edges[i, j]
            end
        end
    end

    active = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_mid = Tensor(SparseByteMap(Pattern()), n)
    active_mid_next = Tensor(SparseByteMap(Pattern()), n)
    any_active = Scalar(false)
    active_cnt = Scalar(0)

    @finch begin
        for j = _
            for i = _
                active[i,j] = edges[i,j] < Inf
            end
        end
    end

    for t in 1:n
        @finch begin
            active_cnt .= 0
            for j = _
                for k = _
                    active_cnt[] += dists_prev[k, j] < Inf && (active[k,j] || active_mid[k])
                end
            end
        end

        println("[t=$t] Active (j || k): $(active_cnt[])")

        # TODO: should we add an active mid check here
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
                    # Its important to have the dist_prev check here because otherwise active_mid will start
                    # doing some unnecessary computations over edges with Inf distances.
                    if  (dists_prev[k, j] < Inf) && (active[k,j] || active_mid[k])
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