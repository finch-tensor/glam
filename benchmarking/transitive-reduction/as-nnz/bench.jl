using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

include("tr-as-1d.jl")
include("tr-as-2d.jl")

mtx = matrixdepot("Pajek/GD06_Java")
A = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx)), Inf)

println("------")
println("[Transitive Reduction 1D] Active counts")
tr_as_nnz_1d_finch_kernel(A)
println("------")
println("[Transitive Reduction 2D] Active counts")
tr_as_nnz_2d_finch_kernel(A)
println("------")