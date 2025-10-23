using Finch

function cc_as_nnz_1d_finch_kernel(edges)
    (n, m) = size(edges)
    @assert n == m

    G = Tensor(Dense(SparseByteMap(Element(false))), edges)
    G_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    result = Tensor(Dense(SparseByteMap(Pattern())), n, n)

    active = Tensor(SparseByteMap(Pattern()), n)
    active_next = Tensor(SparseByteMap(Pattern()), n)
    any_active = Scalar(true)
    active_cnt = Scalar(0)

   @finch begin
        for i = _
            G[i,i] |= true
        end
    end

    @finch for i = _ 
        active[i] = true
    end

    while any_active[]
        @finch begin
            active_cnt .= 0
            for j = _
                for k = _
                    active_cnt[] += active[j] || active[k]
                end
            end
        end

        println("[t=$t] Active (j || k): $(active_cnt[])")

        @finch begin
            for j = _
                if active[j]
                    for i = _
                        G_next[i,j] = G[i,j]
                    end
                end
            end
        end

        @finch begin
            for j = _
                for k = _
                    if active[k] || active[j]
                        for i = _
                            G_next[i,j] |= G[i,k] & G[k,j]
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
                    let is_active = (G[i,j] != G_next[i,j])
                        active_next[j] |= is_active
                        any_active[] |= is_active
                    end
                end
            end
        end

        G_next, G = G, G_next
        active_next, active = active, active_next
    end

    @finch mode=:fast begin
        for j = _
            for i = _
                result[i,j] = G[i,j] & G[j,i]
            end
        end
    end

    return result
end