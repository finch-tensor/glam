using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

function floyd_warshall(n,G,G_prev)
    for k in 1:n
        @finch begin
            for j = _
                for i = _
                    G[i,j] = min(G_prev[i,j], G_prev[i,k] + G_prev[k,j])
                end
            end
        end
        G, G_prev = G_prev, G
    end

    return G_prev
end

mtx = matrixdepot("DIMACS10/luxembourg_osm")
edges = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx)), Inf)[15000:17000,15000:17000]

n = 2001
G = Tensor(Dense(Dense(Element(Inf))), edges)
G_prev = Tensor(Dense(Dense(Element(Inf))),edges)
dt = @elapsed begin
    floyd_warshall(n,G,G_prev)
end

n = 2001
G = Tensor(Dense(Dense(Element(Inf))), edges)
G_prev = Tensor(Dense(Dense(Element(Inf))), edges)
dt = @elapsed begin
    floyd_warshall(n,G,G_prev)
end

print("Time Taken: $dt")