using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

include("pr-base.jl")
# include("pr-as-1d.jl")

function pr_bench(mtx_name, fn_list, truth_fn, d, conv_thres)
    println("------")
    println("[Page Rank] Benchmark results for $mtx_name (time taken(s))")

    mtx = matrixdepot(mtx_name)
    A = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx)), 0)
    expected_res = truth_fn(A, d, conv_thres)

    for pr_fn in fn_list
        fn_name = string(nameof(pr_fn)) 
        if fn_name == "pr_base_finch_kernel"
            time = @belapsed pr_base_finch_kernel($A, $d, $conv_thres)
        elseif fn_name == "pr_as_1d_finch_kernel"
            time = @belapsed pr_as_1d_finch_kernel($A, $d, $conv_thres)
        else
            throw("Unidentified function name!")
        end

        is_correct = expected_res == pr_fn(A, d, conv_thres)
        println("$(nameof(pr_fn)): $time [Correct: $(is_correct)]")
    end

    println("------")
end


graphs = [
    # "Pajek/GD06_Java",
    # "Pajek/California",
    "Pajek/EVA",
    # "vanHeukelum/cage8",
    # "Pajek/Roget"
]

for g in graphs
    pr_bench(
        g, 
        [
            pr_base_finch_kernel,
            # pr_as_1d_finch_kernel
        ], 
        pr_base_finch_kernel,
        0.85,
        1e-6
    )
end