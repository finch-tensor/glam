module Glam_bellman_ford

using Finch

first_arg(x, y...) = x
# Python modes count from the last Julia axis, starting at 0.
finch_size(t, mode) = size(t)[length(size(t)) - mode]

# Free pools of tensors for the GLAM drivers to reuse. A driver acquires the
# tensors its kernels overwrite from the pool of their type, and releases the
# tensors nothing reads again to it. Only the types a driver acquires have a
# pool, and each pool keeps at most GLAM_POOL_CAPACITY tensors, dropping the
# oldest first.
const GLAM_POOL_CAPACITY = 16
const GLAM_POOLS = IdDict{Type, Vector}()

# The transposes the caller provided for this call, each matrix keyed to its
# transpose and each transpose to its matrix. glam_call fills it around the
# driver.
const GLAM_TRANSPOSES = IdDict{Any, Any}()

glam_pool(::Type{T}) where {T} = get!(Vector{T}, GLAM_POOLS, T)::Vector{T}

# A pooled tensor whose Python modes have the extents dims, or else
# alloc(dims...).
function glam_acquire(alloc, pool::Vector{T}, dims) where {T}
    for i in reverse(eachindex(pool))
        reverse(size(pool[i])) == dims && return popat!(pool, i)
    end
    return alloc(dims...)::T
end

function glam_release!(tns::T) where {T}
    pool = get(GLAM_POOLS, T, nothing)
    pool === nothing && return nothing
    length(pool) >= GLAM_POOL_CAPACITY && popfirst!(pool)
    push!(pool::Vector{T}, tns)
    return nothing
end

# Drop every pooled tensor and every provided transpose. The pools are emptied
# in place, since compiled drivers hold their pool vectors in constants.
function glam_clear_pools!()
    foreach(empty!, values(GLAM_POOLS))
    empty!(GLAM_TRANSPOSES)
    return nothing
end

# Release tns unless it is one of the arguments the driver was called with,
# or a transpose the caller provided. The driver binds the result, nothing, to
# the released alias, so releasing it again does nothing.
function glam_release!(tns, args::Tuple)
    any(arg -> arg === tns, args) && return nothing
    haskey(GLAM_TRANSPOSES, tns) || glam_release!(tns)
    return nothing
end

glam_release!(::Nothing, ::Tuple) = nothing

# Transposes the GLAM backend runs outside of Finch kernels.

using SparseArrays

# The transpose of A: the one the caller provided, or else a fresh one.
function glam_transpose(A)
    haskey(GLAM_TRANSPOSES, A) && return GLAM_TRANSPOSES[A]
    return glam_compute_transpose(A)
end

# Transpose a Dense(SparseList) matrix with SparseArrays: view it as a
# SparseMatrixCSC, transpose that, which SparseArrays does with halfperm!,
# and view the result as a Dense(SparseList) matrix again. The ptr and idx
# vectors are 0-based in a PlusOneVector, as the kernels take them, and
# 1-based in a SparseMatrixCSC, so they are shifted on the way in and out.
function glam_compute_transpose(A)
    sparse_lvl = A.lvl.lvl
    n = A.lvl.shape
    m = sparse_lvl.shape
    S = SparseMatrixCSC(
        m, n, sparse_lvl.ptr.data .+ 1, sparse_lvl.idx.data .+ 1, sparse_lvl.lvl.val
    )
    T = copy(transpose(S))
    lvl = Finch.ElementLevel(Finch.fill_value(A), T.nzval)
    lvl = Finch.SparseListLevel(
        lvl, n, Finch.PlusOneVector(T.colptr .- 1), Finch.PlusOneVector(T.rowval .- 1)
    )
    return Finch.Tensor(Finch.DenseLevel(lvl, m))
end

# Out-degrees the GLAM backend computes outside of Finch kernels.

# The out-degrees of the Dense(SparseList) matrix A, as a Dense vector of
# Int64 with fill 0: row i holds ptr[i+1] - ptr[i] entries, so this reads only
# the ptr vector instead of iterating over the matrix.
function glam_out_degree(A)
    ptr = A.lvl.lvl.ptr.data
    n = A.lvl.shape
    deg = Vector{Int64}(undef, n)
    @inbounds for i in 1:n
        deg[i] = ptr[i + 1] - ptr[i]
    end
    return Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, deg), n))
end

# Stored entry counts the GLAM backend computes outside of Finch kernels.

# The number of entries the innermost level of A stores, as an Int64 scalar
# with fill 0. A Dense level stores every position, and a sparse level the
# positions its ptr vector spans, so this reads no index or value vector.
function glam_stored(A)
    n = glam_stored_positions(A.lvl, 1)
    return Finch.Tensor(Finch.ElementLevel(0, Int64[n]))
end

glam_stored_positions(lvl::Finch.ElementLevel, n) = n

function glam_stored_positions(lvl::Finch.DenseLevel, n)
    return glam_stored_positions(lvl.lvl, n * lvl.shape)
end

function glam_stored_positions(
    lvl::Union{Finch.SparseListLevel, Finch.SparseByteMapLevel, Finch.SparseHashLevel},
    n,
)
    return glam_stored_positions(lvl.lvl, lvl.ptr[n + 1] - lvl.ptr[1])
end

# Diagonals the GLAM backend builds outside of Finch kernels.

# The n x n Dense(SparseList) Bool matrix storing true on its diagonal, where
# n is a scalar: row i stores the single column i. The ptr and idx vectors are
# 0-based in a PlusOneVector, as the kernels take them.
function glam_diagonal(n)
    n = Int(n[])
    lvl = Finch.ElementLevel(false, fill(true, n))
    lvl = Finch.SparseListLevel(
        lvl, n, Finch.PlusOneVector(collect(0:n)), Finch.PlusOneVector(collect(0:(n - 1)))
    )
    return Finch.Tensor(Finch.DenseLevel(lvl, n))
end

# block kernel 0
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#0, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_e2836a7ec7aa4ba68e96affabbf0caf9(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1, D, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_a2b7d5c9d9c34aa1a0e6a1e35dc63f48(v0,v1,v2,v3)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v3,v1,v0,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#20 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#20, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_6c215833080c43c8a40e545b47e0215c(v0,v1,v2,v3,v4,v5)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 0
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v5,v0,v2,v3,v1,v4
    end
end)

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#18 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#18, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ea2833c1103b4aca85d14364dce1383a(v0,v1,v2,v3,v4,v5)
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= true
        return v5,v0,v1,v2,v3,v4
    end
end)

# block kernel 4
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #condition#3 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#5, #condition#3, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v10 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_a2c1498530974fd9ac584a5c246d53f5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v13)
        v5 .= Inf
        for v14 = 1:v8
            v5[v14] <<Finch.initwrite(Inf)>>= v0[v14]
        end
        v6 .= Inf
        for v15 = 1:v8
            if !isequal(v0[v15],Inf)
                for v16 = 1:v10
                    v6[v16] <<min>>= (v0[v15] + v1[v16,v15])
                end
            end
        end
        for v17 = 1:v13
            v0[v17] <<min>>= v6[v17]
        end
        v2[] += 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v2[] > finch_size(v1,0))
        return v5,v7,v0,v1,v3,v4,v2
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1)))
# produces: D, P
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v2 = 1
    Finch.@finch_kernel function kernel_b93cd4ce145841428cfb91696dccba84(v0,v1,v2)
        v0 .= Inf
        for v4 = 1:v2
            v0[v4] <<Finch.initwrite(Inf)>>= -1
        end
        return v0,v1
    end
end)

# block kernel 6
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#8 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#11 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#17 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#5, #G_T#8, #G_degree#11, #init_arg#17, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_e9e8ab9202f74420a15cf13822381096(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= 0
        v8[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v8,v0,v4,v5,v6,v7
    end
end)

# block kernel 7
# arguments: #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#8 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#11 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#15 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#5, #G_T#8, #G_degree#11, #changed#15, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_497c6da5c55d4d2aa9f59fa1e1f5ca92(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v8,v3,v4,v5,v6,v7
    end
end)

# block kernel 8
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#8 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#11 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #D_prev#16 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#6 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#16, #D_prev#5, #G_T#8, #G_degree#11, #active#6, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v11 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_d5f2fe1601694574a13f3ae2229c598e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v19)
        v8 .= Inf
        for v20 = 1:v10
            v8[v20] <<Finch.initwrite(Inf)>>= v0[v20]
        end
        v9 .= Inf
        for v21 = 1:v11
            if !isequal(ifelse(!isequal(v1[v21],v0[v21]),v0[v21],Inf),Inf)
                v9[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v1[v21],v0[v21]),v0[v21],Inf)
            end
        end
        for v22 = 1:v19
            if !isequal(v9[v22],Inf)
                v1[v22] := v0[v22]
            end
        end
        return v8,v1,v2,v3,v9,v0,v4,v5,v6,v7
    end
end)

# block kernel 9
# arguments: #active#6 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_degree#11 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#8 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#6_stored#9 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_degree_sum#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#12 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#13 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#14 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#16, #D_prev#5, #G_T#8, #G_degree#11, #active#6, #push_pull_condition#14, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
    Finch.@finch_kernel function kernel_e2fe0ea21ec649bc9fa57f3bf7be3a40(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= 0.0
        for v25 = 1:v15
            v11[] += ifelse(!isequal(v0[v25],Inf),v1[v25],0.0)
        end
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (min(v3[],finch_size(v4,0)) * (v11[] / max(min(v3[],finch_size(v4,0)),1)))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v5,v6,v2,v1,v0,v14,v7,v4,v8,v9,v10
    end
end)

# block kernel 10
# arguments: #active#6 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#8 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#11 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#242 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #D_prev#16, #D_prev#5, #G_T#8, #G_degree#11, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.ShortCircuitScalar{Inf, Float64}()
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_0d16bcdcd9e64d808e9b9feb98b3aa51(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v10 .= Inf
        for v23 = 1:v13
            v11 .= Inf
            for v24 = 1:v12
                v11[] <<min>>= (v0[Finch.follow(v24)] + v1[v24,v23])
            end
            v10[v23] <<min>>= v11[]
        end
        return v2,v3,v1,v4,v5,v10,v6,v7,v8,v9
    end
end)

# block kernel 11
# arguments: #active#6 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#8 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#11 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#16, #D_prev#5, #G_T#8, #G_degree#11, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_037d3cbbb95946238cafc40a57392c48(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= Inf
        for v22 = 1:v11
            if !isequal(v0[v22],Inf)
                for v23 = 1:v13
                    v10[v23] <<min>>= (v0[v22] + v1[v23,v22])
                end
            end
        end
        return v2,v3,v4,v5,v6,v10,v1,v7,v8,v9
    end
end)

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#8 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#11 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#3 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#16, #D_prev#5, #G_T#8, #G_degree#11, #condition#3, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
    Finch.@finch_kernel function kernel_e88f537d85814ba19ee552abaad7cab0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        for v21 = 1:v12
            v0[v21] <<min>>= v1[v21]
        end
        v2[] += 1
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v2[] > finch_size(v3,0))
        return v4,v5,v6,v7,v10,v0,v3,v8,v9,v2
    end
end)

# block kernel 13
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1)))
# produces: D, P
# reuses kernel_b93cd4ce145841428cfb91696dccba84

# block kernel 14
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#8 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#11 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#15 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#5, #G_T#8, #G_degree#11, #changed#15, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
    Finch.@finch_kernel function kernel_8fce5bf2b93c4c9ab5a8e564c936859c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= false
        for v19 = 1:v10
            v9[] |= !isequal(v0[v19],v1[v19])
        end
        return v2,v3,v4,v9,v0,v5,v6,v7,v8
    end
end)

# block kernel 15
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#4 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#4, D, G, source
# reuses kernel_a2b7d5c9d9c34aa1a0e6a1e35dc63f48

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), I :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), #P_argmin#385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=(np.float64(inf), np.int64(-1)))))
# produces: D, P
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel((Inf, -1), Tuple{Float64, Int64}[]), 1))
        v6 = 1
        v8 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_43ac404f1bba4d9aac0bfb532340290b(v0,v1,v2,v3,v4,v5,v6,v8,v12)
        v5 .= (Inf, -1)
        for v13 = 1:v6
            for v14 = 1:v8
                v5[v14] <<Finch.minby>>= ((v0[v13] + ifelse(v1[v14,v13],Inf,v2[v14,v13])), (v13 - 1))
            end
        end
        v4 .= -1
        for v15 = 1:v12
            v4[v15] <<Finch.initwrite(-1)>>= last(v5[v15])
        end
        v4[identity(v3[] + 1)] := -1
        return v0,v4
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, fill(Int64(-1), d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel((Inf, -1), fill(Tuple{Float64, Int64}((Inf, -1)), d1)), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))

function bellman_ford(G, source)
    local _init_arg_0, D, _init_arg_1, P, t, _init_arg_20, _changed_18, _D_prev_5, D_new, _condition_3, _G_T_8, _G_degree_11, _init_arg_17, _changed_15, _D_prev_16, _active_6, __active_6_stored_9, _push_pull_degree_sum_10, _push_pull_cost_12, _push_pull_cost_13, _push_pull_condition_14, _short_circuit_242, _init_arg_4, I, _P_argmin_385
    glam_args = (G, source, )
    _init_arg_0 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_0, G, source, ) = kernel_e2836a7ec7aa4ba68e96affabbf0caf9(G, source, _init_arg_0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_0[]))), Int(_init_arg_0[])))
    _init_arg_0 = glam_release!(_init_arg_0, glam_args)
    _init_arg_1 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1, D, G, source, ) = kernel_a2b7d5c9d9c34aa1a0e6a1e35dc63f48(G, D, source, _init_arg_1)
    P = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, fill(Int64(-1), Int(_init_arg_1[]))), Int(_init_arg_1[])))
    _init_arg_1 = glam_release!(_init_arg_1, glam_args)
    t = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_20 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_20, D, G, P, source, t, ) = kernel_6c215833080c43c8a40e545b47e0215c(D, source, G, P, t, _init_arg_20)
    _init_arg_20 = glam_release!(_init_arg_20, glam_args)
    _changed_18 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_18, D, G, P, source, t, ) = kernel_ea2833c1103b4aca85d14364dce1383a(D, G, P, source, t, _changed_18)
    while _changed_18[]
        _changed_18 = glam_release!(_changed_18, glam_args)
        _D_prev_5 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _condition_3 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_prev_5, _condition_3, D, G, P, source, t, ) = kernel_a2c1498530974fd9ac584a5c246d53f5(D, G, t, P, source, _D_prev_5, D_new, _condition_3, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
        D_new = glam_release!(D_new, glam_args)
        if _condition_3[]
            _condition_3 = glam_release!(_condition_3, glam_args)
            (D, P, ) = kernel_b93cd4ce145841428cfb91696dccba84(D, P, finch_size(D, 0))
            _D_prev_5 = glam_release!(_D_prev_5, glam_args)
            t = glam_release!(t, glam_args)
            return (D, P, )
        else
            _condition_3 = glam_release!(_condition_3, glam_args)
        end
        _G_T_8 = glam_transpose(G)
        _G_degree_11 = glam_out_degree(G)
        _init_arg_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_prev_5, _G_T_8, _G_degree_11, _init_arg_17, D, G, P, source, t, ) = kernel_e9e8ab9202f74420a15cf13822381096(D, _D_prev_5, _G_T_8, _G_degree_11, G, P, source, t, _init_arg_17)
        _init_arg_17 = glam_release!(_init_arg_17, glam_args)
        _changed_15 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_prev_5, _G_T_8, _G_degree_11, _changed_15, D, G, P, source, t, ) = kernel_497c6da5c55d4d2aa9f59fa1e1f5ca92(_D_prev_5, _G_T_8, _G_degree_11, D, G, P, source, t, _changed_15)
        while _changed_15[]
            _changed_15 = glam_release!(_changed_15, glam_args)
            _D_prev_16 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
            _active_6 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(D, 0), ))
            (_D_prev_16, _D_prev_5, _G_T_8, _G_degree_11, _active_6, D, G, P, source, t, ) = kernel_d5f2fe1601694574a13f3ae2229c598e(D, _D_prev_5, _G_T_8, _G_degree_11, G, P, source, t, _D_prev_16, _active_6, finch_size(D, 0), finch_size(_D_prev_5, 0), finch_size(_active_6, 0))
            __active_6_stored_9 = glam_stored(_active_6)
            _push_pull_degree_sum_10 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_cost_12 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _push_pull_cost_13 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_condition_14 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_prev_16, _D_prev_5, _G_T_8, _G_degree_11, _active_6, _push_pull_condition_14, D, G, P, source, t, ) = kernel_e2fe0ea21ec649bc9fa57f3bf7be3a40(_active_6, _G_degree_11, _G_T_8, __active_6_stored_9, G, _D_prev_16, _D_prev_5, D, P, source, t, _push_pull_degree_sum_10, _push_pull_cost_12, _push_pull_cost_13, _push_pull_condition_14, finch_size(_active_6, 0))
            __active_6_stored_9 = glam_release!(__active_6_stored_9, glam_args)
            _push_pull_cost_12 = glam_release!(_push_pull_cost_12, glam_args)
            _push_pull_cost_13 = glam_release!(_push_pull_cost_13, glam_args)
            _push_pull_degree_sum_10 = glam_release!(_push_pull_degree_sum_10, glam_args)
            if _push_pull_condition_14[]
                _push_pull_condition_14 = glam_release!(_push_pull_condition_14, glam_args)
                D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_8, 0), ))
                _short_circuit_242 = Finch.ShortCircuitScalar{Inf, Float64}()
                (_D_prev_16, _D_prev_5, _G_T_8, _G_degree_11, D, D_new, G, P, source, t, ) = kernel_0d16bcdcd9e64d808e9b9feb98b3aa51(_active_6, _G_T_8, _D_prev_16, _D_prev_5, _G_degree_11, D, G, P, source, t, D_new, _short_circuit_242, finch_size(_active_6, 0), finch_size(_G_T_8, 0))
                _active_6 = glam_release!(_active_6, glam_args)
                _short_circuit_242 = glam_release!(_short_circuit_242, glam_args)
            else
                _push_pull_condition_14 = glam_release!(_push_pull_condition_14, glam_args)
                D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                (_D_prev_16, _D_prev_5, _G_T_8, _G_degree_11, D, D_new, G, P, source, t, ) = kernel_037d3cbbb95946238cafc40a57392c48(_active_6, G, _D_prev_16, _D_prev_5, _G_T_8, _G_degree_11, D, P, source, t, D_new, finch_size(_active_6, 0), finch_size(G, 1))
                _active_6 = glam_release!(_active_6, glam_args)
            end
            _condition_3 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_prev_16, _D_prev_5, _G_T_8, _G_degree_11, _condition_3, D, G, P, source, t, ) = kernel_e88f537d85814ba19ee552abaad7cab0(D, D_new, t, G, _D_prev_16, _D_prev_5, _G_T_8, _G_degree_11, P, source, _condition_3, finch_size(D_new, 0))
            D_new = glam_release!(D_new, glam_args)
            if _condition_3[]
                _condition_3 = glam_release!(_condition_3, glam_args)
                (D, P, ) = kernel_b93cd4ce145841428cfb91696dccba84(D, P, finch_size(D, 0))
                _D_prev_16 = glam_release!(_D_prev_16, glam_args)
                _D_prev_5 = glam_release!(_D_prev_5, glam_args)
                _G_T_8 = glam_release!(_G_T_8, glam_args)
                _G_degree_11 = glam_release!(_G_degree_11, glam_args)
                t = glam_release!(t, glam_args)
                return (D, P, )
            else
                _condition_3 = glam_release!(_condition_3, glam_args)
            end
            _changed_15 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_prev_5, _G_T_8, _G_degree_11, _changed_15, D, G, P, source, t, ) = kernel_8fce5bf2b93c4c9ab5a8e564c936859c(D, _D_prev_16, _D_prev_5, _G_T_8, _G_degree_11, G, P, source, t, _changed_15, finch_size(D, 0))
            _D_prev_16 = glam_release!(_D_prev_16, glam_args)
        end
        _changed_15 = glam_release!(_changed_15, glam_args)
        break
    end
    _changed_18 = glam_release!(_changed_18, glam_args)
    _init_arg_4 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_4, D, G, source, ) = kernel_a2b7d5c9d9c34aa1a0e6a1e35dc63f48(G, D, source, _init_arg_4)
    P = glam_release!(P, glam_args)
    t = glam_release!(t, glam_args)
    I = glam_diagonal(_init_arg_4)
    _init_arg_4 = glam_release!(_init_arg_4, glam_args)
    P = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(I, 1), ))
    _P_argmin_385 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(I, 1), ))
    (D, P, ) = kernel_43ac404f1bba4d9aac0bfb532340290b(D, I, G, source, P, _P_argmin_385, finch_size(D, 0), finch_size(I, 1), finch_size(_P_argmin_385, 0))
    _P_argmin_385 = glam_release!(_P_argmin_385, glam_args)
    I = glam_release!(I, glam_args)
    return (D, P, )
end

function glam_call(matrices, transposes, args...)
    empty!(GLAM_TRANSPOSES)
    for (A, A_T) in zip(matrices, transposes)
        GLAM_TRANSPOSES[A] = A_T
        GLAM_TRANSPOSES[A_T] = A
    end
    results = bellman_ford(args...)
    empty!(GLAM_TRANSPOSES)
    return results
end

end
