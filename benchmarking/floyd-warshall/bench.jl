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
    println("Benchmark results for $mtx_name (time taken(s))")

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
            # fw_as_2d_finch_kernel
        ], 
        fw_base_adv_finch_kernel
    )
end


# Graphs
# ------
# "Pajek/California"
# "Pajek/EVA"
# "vanHeukelum/cage8"
# "Pajek/Roget"

# SmallTest = [   
#         0    1    5    Inf Inf Inf; 
#         Inf 0    3    12   Inf Inf; 
#         Inf Inf 0    Inf 2    Inf;
#         Inf Inf Inf 0    Inf Inf;
#         Inf Inf Inf Inf 0    2;
#         Inf Inf Inf 2    Inf 0;
#     ]


# Benchmark results
# Note: The 2D code used here is incorrect, we're simply using it to get an idea

# ------
# Benchmark results for Pajek/EVA (time taken(s))
# fw_base_adv_finch_kernel: 2.265245801 [Correct: true]
# fw_as_1d_finch_kernel: 1.422157828 [Correct: true]
# fw_as_2d_finch_kernel: 5.500641059 [Correct: true]
# ------

# ------
# Benchmark results for Pajek/California (time taken(s))
# fw_base_adv_finch_kernel: 7.133492803 [Correct: true]
# fw_as_1d_finch_kernel: 7.249206471 [Correct: true]
# fw_as_2d_finch_kernel: 8.250073314 [Correct: true]
# ------

# ------
# Benchmark results for Pajek/Roget (time taken(s))
# fw_base_adv_finch_kernel: 1.140622385 [Correct: true]
# fw_as_1d_finch_kernel: 5.88525906 [Correct: true]
# fw_as_2d_finch_kernel: 2.969377985 [Correct: true]
# ------

# ------
# Benchmark results for Pajek/Kohonen (time taken(s))
# fw_base_adv_finch_kernel: 1.650967348 [Correct: true]
# fw_as_1d_finch_kernel: 1.552859282 [Correct: true]
# fw_as_2d_finch_kernel: 2.067975926 [Correct: true]
# ------

# ------
# Benchmark results for vanHeukelum/cage8 (time taken(s))
# fw_base_adv_finch_kernel: 4.297429317 [Correct: true]
# fw_as_1d_finch_kernel: 13.219299235 [Correct: true]
# fw_as_2d_finch_kernel: 3.476449695 [Correct: false]
# ------

# ------
# Benchmark results for Pajek/GD06_Java (time taken(s))
# fw_base_adv_finch_kernel: 1.275915549 [Correct: true]
# fw_as_1d_finch_kernel: 2.219024005 [Correct: true]
# fw_as_2d_finch_kernel: 2.268948645 [Correct: true]
# ------