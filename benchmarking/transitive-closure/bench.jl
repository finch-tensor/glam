using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

include("tc-base.jl")
include("tc-as-1d.jl")
include("tc-as-2d.jl")

function tc_bench(mtx_name, fn_list, truth_fn)
    println("------")
    println("[Transitive Closure] Benchmark results for $mtx_name (time taken(s))")

    mtx = matrixdepot(mtx_name)

    # We cast to boolean values
    if mtx_name == "vanHeukelum/cage8"
        (m,n) = size(mtx)
        for i in 1:m
            for j in 1:n
                mtx[i,j] = mtx[i,j] != 0
            end
        end
    end

    A = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx)), false)
    expected_res = truth_fn(A)

    for tc_fn in fn_list
        fn_name = string(nameof(tc_fn)) 
        if fn_name == "tc_base_finch_kernel"
            time = @belapsed tc_base_finch_kernel($A)
        elseif fn_name == "tc_as_1d_finch_kernel"
            time = @belapsed tc_as_1d_finch_kernel($A)
        elseif fn_name == "tc_as_2d_finch_kernel"
            time = @belapsed tc_as_2d_finch_kernel($A)
        else
            throw("Unidentified function name!")
        end

        is_correct = expected_res == tc_fn(A)
        println("$(nameof(tc_fn)): $time [Correct: $(is_correct)]")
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
    tc_bench(
        g, 
        [
            tc_base_finch_kernel,
            tc_as_1d_finch_kernel,
            tc_as_2d_finch_kernel
        ], 
        tc_base_finch_kernel
    )
end