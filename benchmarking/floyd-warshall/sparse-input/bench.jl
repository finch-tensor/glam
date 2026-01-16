using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

include("fw-base-dense.jl")
include("fw-base-sparse.jl")
include("fw-activeset.jl")

function fw_speed_bench(mtx_name, slice, fn_list)
    """
        Speed Benchmark for Floyd-Warshall algorithm using various kernels
    """
    mtx = matrixdepot(mtx_name)

    # Slice the matrix (if specified)
    if isempty(slice)
        println("[Floyd Warshall] Benchmark results for $mtx_name (time taken(s))")
        A = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx)), Inf)
    else
        println("[Floyd Warshall] Benchmark results for $mtx_name$slice (time taken(s))")
        (n,m) = slice
        mtx_slice = mtx[n:m,n:m]
        A = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx_slice)), Inf)
    end

    # Ensuring that the distance between a node to itself is 0.
    G = Tensor(Dense(Dense(Element(Inf))), A)
    @finch for i = _
        G[i,i] = 0
    end

    for fw_fn in fn_list
        fn_name = string(nameof(fw_fn)) 
        if fn_name == "fw_base_sparse"
            time = @belapsed fw_base_sparse($G) samples=1 evals=1
        elseif fn_name == "fw_base_dense"
            time = @belapsed fw_base_dense($G) samples=1 evals=1
        elseif fn_name == "fw_activeset"
            time = @belapsed fw_activeset($G) samples=1 evals=1
        else
            throw("Unidentified function name!")
        end

        println("$(nameof(fw_fn)): $time")
    end
end

function correctness_check(mtx_name, slice, test_fn, truth_fn, is_debug)
    """
        Compares the result of two kernels and reports true/false
    """
    mtx = matrixdepot(mtx_name)

    # Slice the matrix (if specified)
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

    is_correct = test_fn(G, is_debug) == truth_fn(G, is_debug)
    println("$(nameof(test_fn)) == $(nameof(truth_fn)) : $(is_correct)")
end

function main()
    #####
    ## Case 1: Floyd-Warshall on a sparse graphs
    #####
    graphs = [
        ("Gleich/usroads", (40000, 42000)),
        ("Gleich/usroads", (40000, 43000)),
        ("Gleich/usroads", (40000, 44000))
    ]

    for (g, slice) in graphs
        fw_speed_bench(g, slice, [fw_base_sparse, fw_activeset])
        correctness_check(g, slice, fw_base_sparse, fw_activeset, true)
    end

    #####
    ## Case 2: Floyd-Warshall on a dense graphs
    #####
    # Pending
end

main()