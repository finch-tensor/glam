using Finch

function cc_base_finch_kernel(edges)
    (n, m) = size(edges)
    @assert n == m

    G = Tensor(Dense(SparseByteMap(Element(false))), edges)
    G_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)

    C = Tensor(Dense(SparseByteMap(Pattern())), n, n)
    C_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)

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

    while (C != C_next)
        @finch begin
            G_next .= false
            for j = _
                for k = _
                    for i = _
                        G_next[i,j] |= G[i,k] & G[k,j]
                    end
                end
            end
        end

        @finch begin
            C_next .= false
            for j = _
                for i = _
                    C_next[i,j] = C[i,j] | G_next[i,j]
                end
            end
        end

        C_next, C = C, C_next
        G_next, G = G, G_next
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