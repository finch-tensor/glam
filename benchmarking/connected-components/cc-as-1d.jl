# this gives an incorrect result
using Finch

function cc_as_1d_finch_kernel(edges)
    (n, m) = size(edges)
    @assert n == m

    G = Tensor(Dense(SparseByteMap(Element(false))), edges)
    G_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)

    C = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    C_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)

    active = Tensor(SparseByteMap(Pattern()), n)
    active_next = Tensor(SparseByteMap(Pattern()), n)
    any_active = Scalar(true)

    result = Tensor(Dense(SparseByteMap(Pattern())), n, n)

    @finch begin
        for i = _
            C_next[i,i] = true
        end
    end
    
    @finch begin
        for j = _
            for i = _
                C[i,j] = G[i,j] | C_next[i,j]
            end
        end
    end

    while any_active[]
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
            active_next .= false
            for j = _
                for k = _
                    if active[k] || active[j]
                        for i = _
                            G_next[i,j] = G[i,k] & G[k,j]
                        end
                    end
                end
            end
        end

        @finch begin
            for j = _
                if active[j]
                    for i = _
                        C_next[i,j] = C[i,j]
                    end
                end
            end
        end

        @finch begin
            for j = _
                if active_next[j]
                    for i = _
                        C_next[i,j] = C[i,j] | G_next[i,j]
                    end
                end
            end
        end

        @finch begin
            any_active .= false
            active_next .= false
            for j = _
                for i = _
                    let is_active = (C[i,j] != C_next[i,j])
                        active_next[j] |= is_active
                        any_active[] |= is_active
                    end
                end
            end
        end

        C_next, C = C, C_next
        G_next, G = G, G_next
        active_next, active = active, active_next
    end

    @finch mode=:fast begin
        for j = _
            for i = _
                result[i,j] = C[i,j] & C[j,i]
            end
        end
    end

    return result
end