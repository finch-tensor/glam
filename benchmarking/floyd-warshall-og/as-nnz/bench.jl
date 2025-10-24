using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

include("fw-as-1d.jl")
include("fw-as-2d.jl")

mtx = matrixdepot("Pajek/GD06_Java")
A = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx)), Inf)

println("------")
println("[Floyd Warshall 1D] Active counts")
fw_as_nnz_1d_finch_kernel(A)
println("------")
println("[Floyd Warshall 2D] Active counts")
fw_as_nnz_2d_finch_kernel(A)
println("------")