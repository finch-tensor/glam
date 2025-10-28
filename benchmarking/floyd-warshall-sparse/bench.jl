using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

include("fw-base.jl")
# include("fw-as-1d.jl")
# include("fw-as-1.5d.jl")
include("fw-as-2d.jl")
include("fw-as-2d-sparse.jl")

function fw_speed_bench(mtx_name, slice, fn_list)
    println("------")
    
    mtx = matrixdepot(mtx_name)
    if isempty(slice)
        println("[Floyd Warshall] Benchmark results for $mtx_name (time taken(s))")
        A = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx)), Inf)
    else
        println("[Floyd Warshall] Benchmark results for $mtx_name$slice (time taken(s))")
        (n,m) = slice
        A = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx)), Inf)[n:m,n:m]
    end

    # Ensuring that the distance between a node to itself is 0.
    G = Tensor(Dense(Dense(Element(Inf))), A)
    @finch for i = _
        G[i,i] = 0
    end

    for fw_fn in fn_list
        fn_name = string(nameof(fw_fn)) 
        if fn_name == "fw_base"
            time = @belapsed fw_base($G) samples=1 evals=1
        elseif fn_name == "fw_as_1d"
            time = @belapsed fw_as_1d($G) samples=1 evals=1
        elseif fn_name == "fw_as_1_5d"
            time = @belapsed fw_as_1_5d($G) samples=1 evals=1
        elseif fn_name == "fw_as_2d"
            time = @belapsed fw_as_2d($G) samples=1 evals=1
        elseif fn_name == "fw_as_2d_sparse"
            time = @belapsed fw_as_2d_sparse($G, true) samples=1 evals=1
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
        # Battery on high power mode and charging
        # ("DIMACS10/luxembourg_osm", (15000, 20000)),
        #     fw_as_2d: 1.415035064
        #     fw_base: 3.963816814
        #     Speedup: 2.80x
        # ("DIMACS10/luxembourg_osm", (15000, 23000)),
        #     fw_as_2d: 4.248465695
        #     fw_base: 13.284801425
        #     Speedup: 3.12x
        # ("DIMACS10/luxembourg_osm", (15000, 25000)),
        #     fw_as_2d: 8.272839405
        #     fw_base: 26.170665596
        #     Speedup: 3.16x
        # ("DIMACS10/luxembourg_osm", (15000, 27000)),
        #     fw_as_2d: 15.841487525
        #     fw_base: 49.52151733
        #     Speedup: 3.12x
        ("DIMACS10/luxembourg_osm", (15000, 30000)),
        #     fw_as_2d: 25.383801819
        #     fw_base: 79.552745373
        #     Speedup: 3.13x
        # ("DIMACS10/luxembourg_osm", (15000, 35000)),
        #     fw_as_2d: 87.522227444
        #     fw_base: 289.272235437
        #     Speedup: 3.30x
        # ("DIMACS10/luxembourg_osm", (15000, 40000)),
        #     fw_as_2d: 363.968403971
        #     fw_base: 863.317617048
        #     Speedup: 2.36x
        # ("Gleich/usroads", (15000, 20000)),
            # fw_as_2d: 49.76917021
            # fw_base: 64.263422698
        # ("Gleich/usroads", (15000, 25000)),
            # fw_as_2d: 390.63314692
            # fw_base: 548.028899235
        # ("Gleich/usroads", (15000, 30000)),
        # ("Gleich/usroads", (15000, 35000)),
        # ("Gleich/usroads", (15000, 40000))
    ]

    for (g, slice) in graphs
        fw_speed_bench(
            g,
            slice,
            [ 
                fw_as_2d_sparse
                # fw_as_2d,
                # fw_base, 
                # fw_as_1d, fw_as_1_5d,
            ],
        )

        # fw_correctness_check(
        #     g,
        #     slice,
        #     [ 
        #         fw_base,
        #         # fw_as_1d, fw_as_1_5d,
        #         fw_as_2d 
        #     ],
        #     fw_as_2d,
        #     true
        # )
    end
end

main()