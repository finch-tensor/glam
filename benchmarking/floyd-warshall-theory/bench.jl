using Finch
using BenchmarkTools
using SparseArrays

include("fw-base.jl")
include("fw-base-sparse.jl")
include("fw-as-2d-sparse.jl")
include("fw-as-2d.jl")

function fw_speed_bench(G, slice, fn_list)
    println("------")
    
    if !isempty(slice)
        println("[Floyd Warshall] Benchmark results for G$slice (time taken(s))")
        (n,m) = slice
        G = G[n:m,n:m]
    else
        println("[Floyd Warshall] Benchmark results for G (time taken(s))")
    end

    for fw_fn in fn_list
        fn_name = string(nameof(fw_fn)) 
        if fn_name == "fw_base"
            time = @belapsed fw_base($G) samples=1 evals=1
        elseif fn_name == "fw_base_sparse"
            time = @belapsed fw_base_sparse($G, true) samples=1 evals=1
        elseif fn_name == "fw_as_2d_sparse"
            time = @belapsed fw_as_2d_sparse($G, true) samples=1 evals=1
        elseif fn_name == "fw_as_2d"
            time = @belapsed fw_as_2d($G) samples=1 evals=1
        else
            throw("Unidentified function name!")
        end

        println("$(nameof(fw_fn)): $time")
    end

    println("------")
end

function main()
    # Ensuring that the distance between a node to itself is 0.
    n = 3000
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
        (G,())
    ]

    for (g, slice) in graphs
        fw_speed_bench(
            g,
            slice,
            [ 
                # fw_as_2d,
                # fw_base,
                # fw_base_sparse,
                fw_as_2d_sparse
            ],
        )
    end
end

main()