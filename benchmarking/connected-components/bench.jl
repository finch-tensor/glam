using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

include("cc-base.jl")
include("cc-as-1d.jl")
include("cc-as-2d.jl")

function count_cc(res_mat)
    (n, _) = size(res_mat)

    processed_list = Dict{Int, Bool}()
    new_cc = false
    cc_cnt = 0

    for i = 1:n
        new_cc = false
        for j = 1:n
            if res_mat[i,j] == true
                if !haskey(processed_list,j)
                    new_cc = true
                    processed_list[j] = true
                end
            end
        end
        cc_cnt += new_cc
    end

    return cc_cnt
end

function connected_comp_bench(mtx_name, fn_list, expected_res)
    println("------")
    println("[Connected Components] Benchmark results for $mtx_name (time taken(s))")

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

    for cc_fn in fn_list
        fn_name = string(nameof(cc_fn)) 
        if fn_name == "cc_base_finch_kernel"
            time = @belapsed cc_base_finch_kernel($A)
        elseif fn_name == "cc_as_1d_finch_kernel"
            time = @belapsed cc_as_1d_finch_kernel($A)
        elseif fn_name == "cc_as_2d_finch_kernel"
            time = @belapsed cc_as_2d_finch_kernel($A)
        else
            throw("Unidentified function name!")
        end

        is_correct = expected_res == count_cc(cc_fn(A))
        println("$(nameof(cc_fn)): $time [Correct: $(is_correct)]")
    end

    println("------")
end


graphs = Dict(
    "Pajek/GD06_Java" => 1028,
    "Pajek/California" => 9450,
    "Pajek/EVA" => 8482,
    "vanHeukelum/cage8" => 1,
    "Pajek/Roget" => 77
)

for (g, cc_cnt) in graphs
    connected_comp_bench(
        g, 
        [
            # cc_base_finch_kernel,
            cc_as_1d_finch_kernel,
            # cc_as_2d_finch_kernel
        ], 
        cc_cnt
    )
end