using Finch
using BenchmarkTools
using SparseArrays

include("fw-base.jl")
include("fw-as-2d.jl")

function fw_debug(G, slice, fn)
    println("------")

    if !isempty(slice)
        println("[Floyd Warshall] Debug for G$slice ")
        (n,m) = slice
        G = G[n:m,n:m]
    else
        println("[Floyd Warshall] Debug for G")
    end

    expected_out = fn(G, true)
    println("------")
end

function main()
    # Ensuring that the distance between a node to itself is 0.
    n = 50
    G = Tensor(Dense(Dense(Element(Inf))), n, n)
    for i = 1:n
        G[i,i] = 0
        if i > 1
            G[i,i-1] = 1
        end
        if i < n
            G[i,i+1] = 1
        end
    end

    graphs = [
        (G,(1,10))
    ]

    for (g, slice) in graphs
        fw_debug(g, slice, fw_as_2d)
    end
end

main()