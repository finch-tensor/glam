using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

include("fw-base-sparse.jl")
include("fw-as-sparse-dns.jl")
include("fw-as-sparse-dns-1.5d.jl")

function fw_speed_bench(mtx_name, slice, fn_list)
    println("------")
    
    mtx = matrixdepot(mtx_name)
    if isempty(slice)
        println("[Floyd Warshall] Benchmark results for $mtx_name (time taken(s))")
        A = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx)), Inf)
    else
        println("[Floyd Warshall] Benchmark results for $mtx_name$slice (time taken(s))")
        (n,m) = slice
        mtx_slice = mtx[n:m,n:m]
        A = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx_slice)), Inf)
    end

    println("Zeroing edges from nodes to themselves.")

    # Ensuring that the distance between a node to itself is 0.
    G = Tensor(Dense(Dense(Element(Inf))), A)
    @finch for i = _
        G[i,i] = 0
    end

    println("Triggering benchmark function")

    for fw_fn in fn_list
        fn_name = string(nameof(fw_fn)) 
        if fn_name == "fw_base_sparse"
            time = @belapsed fw_base_sparse($G, true) samples=1 evals=1
        elseif fn_name == "fw_as_sparse_dns"
            time = @belapsed fw_as_sparse_dns($G, true) samples=1 evals=1
        elseif fn_name == "fw_as_sparse_dns_1_5d"
            time = @belapsed fw_as_sparse_dns_1_5d($G, true) samples=1 evals=1
        # elseif fn_name == "fw_as_sparse"
        #     time = @belapsed fw_as_sparse($G, true) samples=1 evals=1
        # elseif fn_name == "fw_as_sparse_dns_1d"
        #     time = @belapsed fw_as_sparse_dns_1d($G, true) samples=1 evals=1
        # elseif fn_name == "fw_as_sparse_dns_dualsparse_opt"
        #     time = @belapsed fw_as_sparse_dns_dualsparse_opt($G, true) samples=1 evals=1
        # elseif fn_name == "fw_as_sparse_dns_dualdense_opt"
        #     time = @belapsed fw_as_sparse_dns_dualdense_opt($G, true) samples=1 evals=1
        else
            throw("Unidentified function name!")
        end

        println("$(nameof(fw_fn)): $time")
    end

    println("------")
end

function main()
    graphs = [
        # ("Gleich/usroads", (40000, 42000))
        # fw_base_sparse: 3.784792969
        # fw_as_sparse_dns: 1.771532166
        # fw_as_sparse_dns_1d: 11.975052624

        # ("Gleich/usroads", (40000, 43000))
        # fw_base_sparse: 38.102044169
        # fw_as_sparse_dns: 14.368012527
        # fw_as_sparse: 26.396009381
        # fw_as_sparse_dns_1d: 62.089887141
        # fw_as_sparse_dns_dualsparse_opt: 15.148576775

        ("Gleich/usroads", (40000, 44000))
        #fw_base_sparse: 262.017998195
        #fw_as_sparse_dns: 88.713006214
    ]

    for (g, slice) in graphs
        fw_speed_bench(
            g,
            slice,
            [ 
                # fw_base_sparse,
                # fw_as_sparse_dns,
                fw_as_sparse_dns_1_5d
            ],
        )
    end
end

main()