using Finch

function cc_as_nnz_2d_finch_kernel(edges)
    (n, m) = size(edges)
    @assert n == m

    G = Tensor(Dense(SparseByteMap(Element(false))), edges)
    G_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    result = Tensor(Dense(SparseByteMap(Pattern())), n, n)

    active = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    active_mid = Tensor(SparseByteMap(Pattern()), n)
    active_mid_next = Tensor(SparseByteMap(Pattern()), n)
    any_active = Scalar(true)
    active_cnt = Scalar(0)

    @finch begin
        for i = _
            G[i,i] |= true
        end
    end

    @finch begin
        for j = _
            for i = _
                active[i,j] = G[i,j]
                active_mid[j] |= G[i,j]
            end
        end
    end

    while any_active[]
        @finch begin
            active_cnt .= 0
            for j = _
                for k = _
                    active_cnt[] += active[k,j] || active_mid[k]
                end
            end
        end

        println("[t=$t] Active (j || k): $(active_cnt[])")

        @finch begin
            for j = _
                for i = _
                    G_next[i,j] = G[i,j]
                end
            end
        end

        @finch begin
            for j = _
                for k = _
                    if (active_mid[k] || active[k,j])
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
            active_mid_next .= false
            for j = _
                for i = _
                    let is_active = (G[i,j] != G_next[i,j])
                        active_next[i,j] |= is_active
                        active_mid_next[j] |= is_active
                        any_active[] |= is_active
                    end
                end
            end
        end

        G_next, G = G, G_next
        active_next, active = active, active_next
        active_mid, active_mid_next = active_mid_next, active_mid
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