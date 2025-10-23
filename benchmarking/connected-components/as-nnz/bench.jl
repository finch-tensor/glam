using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

include("cc-as-1d.jl")
include("cc-as-2d.jl")

mtx = matrixdepot("Pajek/GD06_Java")
A = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx)), Inf)

println("------")
println("[Connected Components 1D] Active counts")
cc_as_nnz_1d_finch_kernel(A)
println("------")
println("[Connected Components 2D] Active counts")
cc_as_nnz_2d_finch_kernel(A)
println("------")