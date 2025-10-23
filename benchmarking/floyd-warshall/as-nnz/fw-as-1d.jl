using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

function fw_as_nnz_1d_finch_kernel(edges)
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

    # Active set is to indicate that an incoming edge on the node has
    # changed in weight
    active = Tensor(SparseByteMap(Pattern()), n)
    active_next = Tensor(SparseByteMap(Pattern()), n)
    any_active = Scalar(false)
    active_cnt = Scalar(0)

    @finch for i = _ 
        active[i] = true
    end

    for t in 1:n
        @finch begin
            active_cnt .= 0
            for j = _
                for k = _
                    active_cnt[] += dists_prev[k, j] < Inf && (active[j] || active[k])
                end
            end
        end

        println("[t=$t] Active (j || k): $(active_cnt[])")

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
                    if (dists_prev[k, j] < Inf) && (active[j] || active[k])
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