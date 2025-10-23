using Finch

function tc_base_finch_kernel(edges)
    (n, m) = size(edges)
    @assert n == m

    G = Tensor(Dense(SparseByteMap(Element(false))), edges)
    G_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)

    @finch begin
        for i = _
            G[i,i] |= true
        end
    end

    while (G != G_next)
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
        G_next, G = G, G_next
    end

    return G
end