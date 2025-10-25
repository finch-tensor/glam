using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

include("fw-base.jl")
include("fw-as-2d-ideal.jl")
include("fw-as-2d.jl")
include("fw-as-1.5d.jl")
include("fw-as-2d-v2.jl")

function fw_speed_bench(mtx_name, fn_list)
    println("------")
    println("[Floyd Warshall] Benchmark results for $mtx_name (time taken(s))")

    mtx = matrixdepot(mtx_name)
    A = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx)), Inf)[15000:19000,15000:19000]

    for fw_fn in fn_list
        fn_name = string(nameof(fw_fn)) 
        if fn_name == "fw_base"
            time = @belapsed fw_base($A) samples=1 evals=1
        elseif fn_name == "fw_as_2d_v2"
            time = @belapsed fw_as_2d_v2($A) samples=1 evals=1
        elseif fn_name == "fw_as_1_5d"
            time = @belapsed fw_as_1_5d($A) samples=1 evals=1
        elseif fn_name == "fw_as_2d"
            time = @belapsed fw_as_2d($A) samples=1 evals=1
        elseif fn_name == "fw_as_2d_ideal"
            time = @belapsed fw_as_2d_ideal($A) samples=1 evals=1
        else
            throw("Unidentified function name!")
        end

        println("$(nameof(fw_fn)): $time")
    end

    println("------")
end

fw_speed_bench(
    # "SNAP/CollegeMsg", 
    # "DIMACS10/delaunay_n11",
    "DIMACS10/luxembourg_osm",
    [
        fw_as_2d_v2
        # fw_as_2d,
        # fw_as_2d_ideal,
        # fw_as_1_5d,
        # fw_base
    ]
)