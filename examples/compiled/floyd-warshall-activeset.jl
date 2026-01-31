using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

function floyd_warshall(G,n,t,active_sum,G_prev_2,G_active_2)
    t_2 = copyto!(similar(t),t)
    @finch begin
        t[] = 0
    end
    @finch begin
        active_sum[] = 1
    end
    @finch begin
        for i_1 = _
            for i_0 = _
                G_active_2[i_0,i_1] = true
            end
        end
    end
    while t[] < n[] && active_sum[] > 0
        @finch begin
            for i_1 = _
                for i_0 = _
                    if G_active_2[i_0,i_1]
                        G_prev_2[i_0,i_1] = G[i_0,i_1]
                    end
                end
            end
        end
        @finch begin
            for j = _
                for k = _
                    for i = _
                        if G_active_2[i,k] || G_active_2[k,j]
                            G_prev_2[i,j] <<min>>= G[i,k] + G[k,j]
                        end
                    end
                end
            end
        end
        G, G_prev_2 = G_prev_2, G
        @finch G_active_2 .= false
        @finch begin
            for i_1 = _
                for i_0 = _
                    G_active_2[i_0,i_1] = G[i_0,i_1] != G_prev_2[i_0,i_1]
                end
            end
        end
        @finch begin
            t_2[] = t[] + 1
        end
        t, t_2 = t_2, t
        @finch active_sum .= 0
        @finch begin
            for i_1 = _
                for i_0 = _
                    active_sum[] += G_active_2[i_0,i_1]
                end
            end
        end
    end
    return G
end

mtx = matrixdepot("DIMACS10/luxembourg_osm")
edges = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx)), Inf)[15000:17000,15000:17000]
G = Tensor(Dense(Dense(Element(Inf))), edges)
t = Scalar(0)
active_sum = Scalar(0)
n = Scalar(2001)
G_prev_2 = Tensor(Dense(Dense(Element(Inf))), 2001, 2001)
G_active_2 = Tensor(Dense(SparseByteMap(Pattern())), 2001, 2001)
dt = @elapsed begin
    floyd_warshall(G,n,t,active_sum,G_prev_2,G_active_2)
end

G = Tensor(Dense(Dense(Element(Inf))), edges)
t = Scalar(0)
active_sum = Scalar(0)
n = Scalar(2001)
G_prev_2 = Tensor(Dense(Dense(Element(Inf))), 2001, 2001)
G_active_2 = Tensor(Dense(SparseByteMap(Pattern())), 2001, 2001)
dt = @elapsed begin
    floyd_warshall(G,n,t,active_sum,G_prev_2,G_active_2)
end

print("Time Taken: $dt")