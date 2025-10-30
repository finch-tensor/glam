using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

include("fw-base-sparse.jl")
include("fw-as-sparse.jl")
include("fw-as-sparse-dns.jl")
include("fw-base-sparse-dns.jl")
include("fw-as-sparse-int.jl")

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
        elseif fn_name == "fw_as_sparse_int"
            time = @belapsed fw_as_sparse_int($G, true) samples=1 evals=1
        elseif fn_name == "fw_base_sparse_dns"
            time = @belapsed fw_base_sparse_dns($G, true) samples=1 evals=1
        elseif fn_name == "fw_as_sparse_dns"
            time = @belapsed fw_as_sparse_dns($G, true) samples=1 evals=1
        elseif fn_name == "fw_as_sparse"
            time = @belapsed fw_as_sparse($G, true) samples=1 evals=1
        else
            throw("Unidentified function name!")
        end

        println("$(nameof(fw_fn)): $time")
    end

    println("------")
end

function fw_correctness_check(mtx_name, slice, fn_list, truth_fn, print_as_size)
    println("------")
    mtx = matrixdepot(mtx_name)
    if isempty(slice)
        println("[Floyd Warshall] Correctness Check for $mtx_name")
        A = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx)), Inf)
    else
        println("[Floyd Warshall] Correctness Check for $mtx_name$slice")
        (n,m) = slice
        A = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx)), Inf)[n:m,n:m]
    end

    # Ensuring that the distance between a node to itself is 0.
    G = Tensor(Dense(Dense(Element(Inf))), A)
    @finch for i = _
        G[i,i] = 0
    end

    expected_out = truth_fn(G, print_as_size)
    for fw_fn in fn_list
        is_correct = expected_out == fw_fn(G, print_as_size)
        println("$(nameof(fw_fn)): [Correct=$(is_correct)]")
    end
    println("------")
end

function main()
    graphs = [
        # ("DIMACS10/luxembourg_osm", (15000, 27000)),
        # fw_as_sparse: 8.374241128
        # fw_base_sparse: 8.76264316
        # fw_base_sparse_bm: 10.203250345
        # fw_base_dense: 60.804198965
        # fw_as_sparse_int: 7.988869831

        # ("DIMACS10/luxembourg_osm", (15000, 35000)),
        # fw_as_sparse_int: 50.216948766
        # fw_as_sparse: 52.56271152
        # fw_base_sparse: 45.498728303
        # fw_base_sparse_bm: 74.460184381

        ("DIMACS10/luxembourg_osm", (15000, 40000)),
        # fw_as_sparse: 349.168100095
        # fw_as_sparse_dns: 362.12404634
        # fw_as_sparse_int: 317.180480431
        # fw_base_sparse: 421.116985901
    ]

    for (g, slice) in graphs
        fw_speed_bench(
            g,
            slice,
            [ 
                # fw_as_sparse_dns,
                # fw_as_sparse,
                # fw_base_sparse_dns
                fw_base_sparse
                # fw_as_sparse_int
            ],
        )

        # fw_correctness_check(
        #     g,
        #     slice,
        #     [ 
        #         fw_as_sparse_dns,
        #         fw_as_sparse,
        #         fw_base_sparse
        #     ],
        #     fw_as_sparse_dns,
        #     true
        # )
    end
end

main()