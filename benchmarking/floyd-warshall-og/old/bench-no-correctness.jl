using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

include("fw-base.jl")
include("fw-base-adv.jl")
include("fw-as-1d.jl")
include("fw-as-1.5d.jl")
include("fw-as-2d.jl")
include("fw-as-2d-opt.jl")
include("fw-as-mixed.jl")

function floydwarshall_bench_no_correctness(mtx_name, fn_list)
    println("------")
    println("[Floyd Warshall] Benchmark results for $mtx_name (time taken(s))")

    mtx = matrixdepot(mtx_name)
    A = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx)), Inf)

    for fw_fn in fn_list
        fn_name = string(nameof(fw_fn)) 
        if fn_name == "fw_base_adv_finch_kernel"
            time = @belapsed fw_base_adv_finch_kernel($A) samples=1 evals=1
        elseif fn_name == "fw_as_mixed_finch_kernel"
            time = @belapsed fw_as_mixed_finch_kernel($A) samples=1 evals=1
        elseif fn_name == "fw_as_2d_opt_finch_kernel"
            time = @belapsed fw_as_2d_opt_finch_kernel($A) samples=1 evals=1
        elseif fn_name == "fw_as_1d_finch_kernel"
            time = @belapsed fw_as_1d_finch_kernel($A) samples=1 evals=1
        elseif fn_name == "fw_as_1_5d_finch_kernel"
            time = @belapsed fw_as_1_5d_finch_kernel($A) samples=1 evals=1
        elseif fn_name == "fw_as_2d_finch_kernel"
            time = @belapsed fw_as_2d_finch_kernel($A) samples=1 evals=1
        else
            throw("Unidentified function name!")
        end

        println("$(nameof(fw_fn)): $time")
    end

    println("------")
end

graphs = [
    # "Pajek/GD06_Java",
    # "Pajek/California",
    # "Pajek/EVA",
    # "Pajek/Roget",
    # "vanHeukelum/cage8",
    # "Pajek/CSphd"
    "vanHeukelum/cage9" 
]

for g in graphs
    floydwarshall_bench_no_correctness(
        g, 
        [
            fw_as_1_5d_finch_kernel,
            fw_as_1d_finch_kernel,
            fw_as_2d_finch_kernel,
            # fw_as_mixed_finch_kernel,
            # fw_base_adv_finch_kernel,
            # fw_as_2d_opt_finch_kernel 
        ]
    )
end


# Cage9 scores
# fw_as_1_5d_finch_kernel: 263.364419476
# fw_base_adv_finch_kernel: 395.853382006


# 1.5d
# [Floyd Warshall] Benchmark results for vanHeukelum/cage9 (time taken(s))
# [t=1] Active count: 12489156
# [t=2] Active count: 190806
# [t=3] Active count: 1701643
# [t=4] Active count: 8090710
# [t=5] Active count: 4925367
# [t=6] Active count: 1645702
# [t=7] Active count: 712959
# [t=8] Active count: 271583
# [t=9] Active count: 88378
# [t=10] Active count: 23229
# [t=11] Active count: 5250
# [t=12] Active count: 955
# [t=13] Active count: 101
# [t=14] Active count: 12
# [t=15] Active count: 2