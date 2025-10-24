using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

include("fw-base.jl")
include("fw-base-adv.jl")
include("fw-as-1d.jl")
include("fw-as-2d.jl")

function floydwarshall_bench(mtx_name, fn_list, truth_fn)
    println("------")
    println("[Floyd Warshall] Benchmark results for $mtx_name (time taken(s))")

    mtx = matrixdepot(mtx_name)
    A = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx)), Inf)
    expected_res = truth_fn(A)

    for fw_fn in fn_list
        fn_name = string(nameof(fw_fn)) 
        if fn_name == "fw_base_adv_finch_kernel"
            time = @belapsed fw_base_adv_finch_kernel($A)
        elseif fn_name == "fw_as_1d_finch_kernel"
            time = @belapsed fw_as_1d_finch_kernel($A)
        elseif fn_name == "fw_as_2d_finch_kernel"
            time = @belapsed fw_as_2d_finch_kernel($A)
        else
            throw("Unidentified function name!")
        end

        is_correct = expected_res == fw_fn(A)
        println("$(nameof(fw_fn)): $time [Correct: $(is_correct)]")
    end

    println("------")
end


graphs = [
    "Pajek/GD06_Java",
    "Pajek/California",
    "Pajek/EVA",
    "vanHeukelum/cage8",
    "Pajek/Roget"
]

for g in graphs
    floydwarshall_bench(
        g, 
        [
            fw_base_adv_finch_kernel,
            fw_as_1d_finch_kernel,
            fw_as_2d_finch_kernel
        ], 
        fw_base_adv_finch_kernel
    )
end

# SmallTest = [   
#         0    1    5    Inf Inf Inf; 
#         Inf 0    3    12   Inf Inf; 
#         Inf Inf 0    Inf 2    Inf;
#         Inf Inf Inf 0    Inf Inf;
#         Inf Inf Inf Inf 0    2;
#         Inf Inf Inf 2    Inf 0;
#     ]