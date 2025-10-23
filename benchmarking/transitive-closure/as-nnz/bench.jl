using Finch
using MatrixDepot
using BenchmarkTools
using SparseArrays

include("tc-as-1d.jl")
include("tc-as-2d.jl")

mtx = matrixdepot("Pajek/GD06_Java")
A = redefault!(Tensor(SparseMatrixCSC{Float64}(mtx)), Inf)

println("------")
println("[Transitive Closure 1D] Active counts")
tc_as_nnz_1d_finch_kernel(A)
println("------")
println("[Transitive Closure 2D] Active counts")
tc_as_nnz_2d_finch_kernel(A)
println("------")