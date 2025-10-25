using Finch

# This code looks wrong

function tr_base_finch_kernel(edges)
    (n, m) = size(edges)
    @assert n == m

    G = Tensor(Dense(SparseByteMap(Element(false))), edges)
    G_next = Tensor(Dense(SparseByteMap(Pattern())), n, n)

    @finch begin
        for i = _
            G[i,i] &= false
        end
    end

    while (G != G_next)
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
                    for i = _
                        G_next[i,j] &= (G[i,k] != 0) || (G[k,j] != 0)
                    end
                end
            end
        end
        G_next, G = G, G_next
    end

    return G
end