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
    Finch.@finch_kernel function kernel_4ebc14c046404389a068bf0398066b75(v0,v1,v2)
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
    Finch.@finch_kernel function kernel_e41500c644874cd2b9249f84742d1f0e(v0,v1,v2,v3)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v3,v1,v0,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#30, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_417b9f05d7fc431ea436ffbe7fa709f9(v0,v1,v2,v3,v4,v5)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#28 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#28, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_29d1157425234260956cbb732bf47483(v0,v1,v2,v3,v4,v5)
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= true
        return v5,v0,v1,v2,v3,v4
    end
end)

# block kernel 4
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #condition#3 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#5, #condition#3, D, D_new, G, P, source, t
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
    Finch.@finch_kernel function kernel_5883a34119894ee4a14aff101ba70669(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v13)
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
        return v5,v7,v0,v6,v1,v3,v4,v2
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1)))
# produces: D, P
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v2 = 1
    Finch.@finch_kernel function kernel_7967f57f85b342df9a4dd78e13c77465(v0,v1,v2)
        v0 .= Inf
        for v4 = 1:v2
            v0[v4] <<Finch.initwrite(Inf)>>= -1
        end
        return v0,v1
    end
end)

# block kernel 6
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#27 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#5, #G_T#11, #G_degree#14, #init_arg#27, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_dc626e788f7c47a69be169fbc73fac19(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v9,v0,v4,v5,v6,v7,v8
    end
end)

# block kernel 7
# arguments: #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#25 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#5, #G_T#11, #G_degree#14, #changed#25, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_99c3772c752e44acae6212853504fd2a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v9,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 8
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #D_prev#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#6 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#26, #D_prev#5, #G_T#11, #G_degree#14, #active#6, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
        v12 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_1f0bbe1422084435be06dc42ccf57a2f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v21)
        v9 .= Inf
        for v22 = 1:v11
            v9[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        v10 .= Inf
        for v23 = 1:v12
            if !isequal(ifelse(!isequal(v1[v23],v0[v23]),0,Inf),Inf)
                v10[v23] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v1[v23],v0[v23]),0,Inf)
            end
        end
        for v24 = 1:v21
            if !isequal(v10[v24],Inf)
                v1[v24] := v0[v24]
            end
        end
        return v9,v1,v2,v3,v10,v0,v4,v5,v6,v7,v8
    end
end)

# block kernel 9
# arguments: #active#6 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_degree#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#6_stored#12 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_degree_sum#13 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#15 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#16 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#17 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#26, #D_prev#5, #G_T#11, #G_degree#14, #active#6, #push_pull_condition#17, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
    Finch.@finch_kernel function kernel_bcf5b8a94cf94a10a04b5f16319e3244(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= 0.0
        for v27 = 1:v16
            v12[] += ifelse(!isequal(v0[v27],Inf),v1[v27],0.0)
        end
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= (min(v3[],finch_size(v4,0)) * (v12[] / max(min(v3[],finch_size(v4,0)),1)))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v13[] <= v14[])
        return v5,v6,v2,v1,v0,v15,v7,v8,v4,v9,v10,v11
    end
end)

# block kernel 10
# arguments: #active#6 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active_result#9 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#264 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #D_prev#26, #D_prev#5, #G_T#11, #G_degree#14, #active_result#9, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_60012a91fee44363868fbb5a72b65a05(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        for v25 = 1:v14
            v12 .= Inf
            for v26 = 1:v13
                v12[] <<min>>= (v0[Finch.follow(v26)] + v1[v26,v25])
            end
            if !isequal(v12[],Inf)
                v11[v25] <<min>>= v12[]
            end
        end
        return v2,v3,v1,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 11
# arguments: #active#6 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active_result#9 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#26, #D_prev#5, #G_T#11, #G_degree#14, #active_result#9, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_9026c8b5ee62485a93b225ab4b48372d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v11 .= Inf
        for v24 = 1:v12
            if !isequal(v0[v24],Inf)
                for v25 = 1:v14
                    if !isequal((v0[v24] + v1[v25,v24]),Inf)
                        v11[v25] <<min>>= (v0[v24] + v1[v25,v24])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v11,v6,v7,v1,v8,v9,v10
    end
end)

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#9_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_T#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#9 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_degree_sum#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#23 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#24 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#26, #D_prev#5, #G_T#11, #G_degree#14, #active_result#9, #push_pull_condition#24, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
    Finch.@finch_kernel function kernel_819d0514e98c458d81f93e9b517195cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= 0.0
        for v27 = 1:v16
            v12[] += ifelse(!isequal(v0[v27],Inf),v1[v27],0.0)
        end
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= min(v2[],finch_size(v3,0))
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= (min(finch_size(v0,0),finch_size(v4,0)) * min(v2[],(v12[] / max(min(finch_size(v0,0),finch_size(v4,0)),1))))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v13[] <= v14[])
        return v5,v6,v3,v1,v7,v15,v0,v8,v4,v9,v10,v11
    end
end)

# block kernel 13
# arguments: #active_result#9 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_new#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#387 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #D_new_new#7, #D_prev#26, #D_prev#5, #G_T#11, #G_degree#14, #active_result#9, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_88376fcd0a5040969ad1a65c23d5ce5e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        for v25 = 1:v13
            if !isequal(v0[v25],Inf)
                v12 .= Inf
                for v26 = 1:v14
                    v12[] <<min>>= (ifelse(!isequal(v0[v25],Inf),0,Inf) + v1[v26] + v2[v26,v25])
                end
                v11[v25] <<min>>= v12[]
            end
        end
        return v11,v3,v4,v2,v5,v0,v1,v6,v7,v8,v9,v10
    end
end)

# block kernel 14
# arguments: #active_result#9 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_new#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_new_new#7, #D_prev#26, #D_prev#5, #G_T#11, #G_degree#14, #active_result#9, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_9e2cf1baf5cc4e3d940328fa2be1a8bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v24 = 1:v13
            if !isequal(v1[v24],Inf)
                for v25 = 1:v12
                    v11[v25] <<min>>= (ifelse(!isequal(v0[Finch.follow(v25)],Inf),0,Inf) + v1[v24] + v2[v25,v24])
                end
            end
        end
        return v11,v3,v4,v5,v6,v0,v1,v7,v2,v8,v9,v10
    end
end)

# block kernel 15
# arguments: #active_result#9 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_merged#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #condition#3 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#26, #D_prev#5, #G_T#11, #G_degree#14, #condition#3, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_902d9ea044d34d95b603197ff948b26a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v26)
        v12 .= Inf
        for v27 = 1:v14
            v12[v27] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v27],Inf),v1[v27],v2[v27])
        end
        for v28 = 1:v26
            v3[v28] <<min>>= v12[v28]
        end
        v4[] += 1
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v4[] > finch_size(v5,0))
        return v6,v7,v8,v9,v13,v3,v12,v5,v10,v11,v4
    end
end)

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1)))
# produces: D, P
# reuses kernel_7967f57f85b342df9a4dd78e13c77465

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#25 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#5, #G_T#11, #G_degree#14, #changed#25, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
    Finch.@finch_kernel function kernel_ca50eab67afe4473be93c5d8378f62c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v21 = 1:v11
            v10[] |= !isequal(v0[v21],v1[v21])
        end
        return v2,v3,v4,v10,v0,v5,v6,v7,v8,v9
    end
end)

# block kernel 18
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#4 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#4, D, G, source
# reuses kernel_e41500c644874cd2b9249f84742d1f0e

# block kernel 19
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), I :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), #P_argmin#549 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=(np.float64(inf), np.int64(-1)))))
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
    Finch.@finch_kernel function kernel_006fb1797adc40f9983795507ca18453(v0,v1,v2,v3,v4,v5,v6,v8,v12)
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
    local _init_arg_0, D, _init_arg_1, P, t, _init_arg_30, _changed_28, _D_prev_5, D_new, _condition_3, _G_T_11, _G_degree_14, _init_arg_27, _changed_25, _D_prev_26, _active_6, __active_6_stored_12, _push_pull_degree_sum_13, _push_pull_cost_15, _push_pull_cost_16, _push_pull_condition_17, _active_result_9, _short_circuit_264, __active_result_9_stored_19, _push_pull_degree_sum_20, _push_pull_cost_22, _push_pull_cost_23, _push_pull_condition_24, _D_new_new_7, _short_circuit_387, _D_new_merged_8, _init_arg_4, I, _P_argmin_549
    glam_args = (G, source, )
    _init_arg_0 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_0, G, source, ) = kernel_4ebc14c046404389a068bf0398066b75(G, source, _init_arg_0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_0[]))), Int(_init_arg_0[])))
    _init_arg_0 = glam_release!(_init_arg_0, glam_args)
    _init_arg_1 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1, D, G, source, ) = kernel_e41500c644874cd2b9249f84742d1f0e(G, D, source, _init_arg_1)
    P = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, fill(Int64(-1), Int(_init_arg_1[]))), Int(_init_arg_1[])))
    _init_arg_1 = glam_release!(_init_arg_1, glam_args)
    t = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_30 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_30, D, G, P, source, t, ) = kernel_417b9f05d7fc431ea436ffbe7fa709f9(D, source, G, P, t, _init_arg_30)
    _init_arg_30 = glam_release!(_init_arg_30, glam_args)
    _changed_28 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_28, D, G, P, source, t, ) = kernel_29d1157425234260956cbb732bf47483(D, G, P, source, t, _changed_28)
    while _changed_28[]
        _changed_28 = glam_release!(_changed_28, glam_args)
        _D_prev_5 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _condition_3 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_prev_5, _condition_3, D, D_new, G, P, source, t, ) = kernel_5883a34119894ee4a14aff101ba70669(D, G, t, P, source, _D_prev_5, D_new, _condition_3, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
        if _condition_3[]
            _condition_3 = glam_release!(_condition_3, glam_args)
            (D, P, ) = kernel_7967f57f85b342df9a4dd78e13c77465(D, P, finch_size(D, 0))
            _D_prev_5 = glam_release!(_D_prev_5, glam_args)
            D_new = glam_release!(D_new, glam_args)
            t = glam_release!(t, glam_args)
            return (D, P, )
        else
            _condition_3 = glam_release!(_condition_3, glam_args)
        end
        _G_T_11 = glam_transpose(G)
        _G_degree_14 = glam_out_degree(G)
        _init_arg_27 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_prev_5, _G_T_11, _G_degree_14, _init_arg_27, D, D_new, G, P, source, t, ) = kernel_dc626e788f7c47a69be169fbc73fac19(D, _D_prev_5, _G_T_11, _G_degree_14, D_new, G, P, source, t, _init_arg_27)
        _init_arg_27 = glam_release!(_init_arg_27, glam_args)
        _changed_25 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_prev_5, _G_T_11, _G_degree_14, _changed_25, D, D_new, G, P, source, t, ) = kernel_99c3772c752e44acae6212853504fd2a(_D_prev_5, _G_T_11, _G_degree_14, D, D_new, G, P, source, t, _changed_25)
        while _changed_25[]
            _changed_25 = glam_release!(_changed_25, glam_args)
            _D_prev_26 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
            _active_6 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(D, 0), ))
            (_D_prev_26, _D_prev_5, _G_T_11, _G_degree_14, _active_6, D, D_new, G, P, source, t, ) = kernel_1f0bbe1422084435be06dc42ccf57a2f(D, _D_prev_5, _G_T_11, _G_degree_14, D_new, G, P, source, t, _D_prev_26, _active_6, finch_size(D, 0), finch_size(_D_prev_5, 0), finch_size(_active_6, 0))
            __active_6_stored_12 = glam_stored(_active_6)
            _push_pull_degree_sum_13 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_cost_15 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _push_pull_cost_16 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_condition_17 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_prev_26, _D_prev_5, _G_T_11, _G_degree_14, _active_6, _push_pull_condition_17, D, D_new, G, P, source, t, ) = kernel_bcf5b8a94cf94a10a04b5f16319e3244(_active_6, _G_degree_14, _G_T_11, __active_6_stored_12, G, _D_prev_26, _D_prev_5, D, D_new, P, source, t, _push_pull_degree_sum_13, _push_pull_cost_15, _push_pull_cost_16, _push_pull_condition_17, finch_size(_active_6, 0))
            __active_6_stored_12 = glam_release!(__active_6_stored_12, glam_args)
            _push_pull_cost_15 = glam_release!(_push_pull_cost_15, glam_args)
            _push_pull_cost_16 = glam_release!(_push_pull_cost_16, glam_args)
            _push_pull_degree_sum_13 = glam_release!(_push_pull_degree_sum_13, glam_args)
            if _push_pull_condition_17[]
                _push_pull_condition_17 = glam_release!(_push_pull_condition_17, glam_args)
                _active_result_9 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_11, 0), ))
                _short_circuit_264 = Finch.ShortCircuitScalar{Inf, Float64}()
                (_D_prev_26, _D_prev_5, _G_T_11, _G_degree_14, _active_result_9, D, D_new, G, P, source, t, ) = kernel_60012a91fee44363868fbb5a72b65a05(_active_6, _G_T_11, _D_prev_26, _D_prev_5, _G_degree_14, D, D_new, G, P, source, t, _active_result_9, _short_circuit_264, finch_size(_active_6, 0), finch_size(_G_T_11, 0))
                _active_6 = glam_release!(_active_6, glam_args)
                _short_circuit_264 = glam_release!(_short_circuit_264, glam_args)
            else
                _push_pull_condition_17 = glam_release!(_push_pull_condition_17, glam_args)
                _active_result_9 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                (_D_prev_26, _D_prev_5, _G_T_11, _G_degree_14, _active_result_9, D, D_new, G, P, source, t, ) = kernel_9026c8b5ee62485a93b225ab4b48372d(_active_6, G, _D_prev_26, _D_prev_5, _G_T_11, _G_degree_14, D, D_new, P, source, t, _active_result_9, finch_size(_active_6, 0), finch_size(G, 1))
                _active_6 = glam_release!(_active_6, glam_args)
            end
            __active_result_9_stored_19 = glam_stored(_active_result_9)
            _push_pull_degree_sum_20 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_cost_22 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _push_pull_cost_23 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_condition_24 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_prev_26, _D_prev_5, _G_T_11, _G_degree_14, _active_result_9, _push_pull_condition_24, D, D_new, G, P, source, t, ) = kernel_819d0514e98c458d81f93e9b517195cf(D, _G_degree_14, __active_result_9_stored_19, _G_T_11, G, _D_prev_26, _D_prev_5, _active_result_9, D_new, P, source, t, _push_pull_degree_sum_20, _push_pull_cost_22, _push_pull_cost_23, _push_pull_condition_24, finch_size(D, 0))
            __active_result_9_stored_19 = glam_release!(__active_result_9_stored_19, glam_args)
            _push_pull_cost_22 = glam_release!(_push_pull_cost_22, glam_args)
            _push_pull_cost_23 = glam_release!(_push_pull_cost_23, glam_args)
            _push_pull_degree_sum_20 = glam_release!(_push_pull_degree_sum_20, glam_args)
            if _push_pull_condition_24[]
                _push_pull_condition_24 = glam_release!(_push_pull_condition_24, glam_args)
                _D_new_new_7 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_9, 0), ))
                _short_circuit_387 = Finch.ShortCircuitScalar{Inf, Float64}()
                (_D_new_new_7, _D_prev_26, _D_prev_5, _G_T_11, _G_degree_14, _active_result_9, D, D_new, G, P, source, t, ) = kernel_88376fcd0a5040969ad1a65c23d5ce5e(_active_result_9, D, _G_T_11, _D_prev_26, _D_prev_5, _G_degree_14, D_new, G, P, source, t, _D_new_new_7, _short_circuit_387, finch_size(_active_result_9, 0), finch_size(D, 0))
                _short_circuit_387 = glam_release!(_short_circuit_387, glam_args)
            else
                _push_pull_condition_24 = glam_release!(_push_pull_condition_24, glam_args)
                _D_new_new_7 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_9, 0), ))
                (_D_new_new_7, _D_prev_26, _D_prev_5, _G_T_11, _G_degree_14, _active_result_9, D, D_new, G, P, source, t, ) = kernel_9e2cf1baf5cc4e3d940328fa2be1a8bc(_active_result_9, D, G, _D_prev_26, _D_prev_5, _G_T_11, _G_degree_14, D_new, P, source, t, _D_new_new_7, finch_size(_active_result_9, 0), finch_size(D, 0))
            end
            _D_new_merged_8 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_9, 0), ))
            _condition_3 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_release!(D_new, glam_args)
            (_D_prev_26, _D_prev_5, _G_T_11, _G_degree_14, _condition_3, D, D_new, G, P, source, t, ) = kernel_902d9ea044d34d95b603197ff948b26a(_active_result_9, _D_new_new_7, D_new, D, t, G, _D_prev_26, _D_prev_5, _G_T_11, _G_degree_14, P, source, _D_new_merged_8, _condition_3, finch_size(_active_result_9, 0), finch_size(_D_new_merged_8, 0))
            _D_new_new_7 = glam_release!(_D_new_new_7, glam_args)
            _active_result_9 = glam_release!(_active_result_9, glam_args)
            if _condition_3[]
                _condition_3 = glam_release!(_condition_3, glam_args)
                (D, P, ) = kernel_7967f57f85b342df9a4dd78e13c77465(D, P, finch_size(D, 0))
                _D_prev_26 = glam_release!(_D_prev_26, glam_args)
                _D_prev_5 = glam_release!(_D_prev_5, glam_args)
                _G_T_11 = glam_release!(_G_T_11, glam_args)
                _G_degree_14 = glam_release!(_G_degree_14, glam_args)
                D_new = glam_release!(D_new, glam_args)
                t = glam_release!(t, glam_args)
                return (D, P, )
            else
                _condition_3 = glam_release!(_condition_3, glam_args)
            end
            _changed_25 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_prev_5, _G_T_11, _G_degree_14, _changed_25, D, D_new, G, P, source, t, ) = kernel_ca50eab67afe4473be93c5d8378f62c2(D, _D_prev_26, _D_prev_5, _G_T_11, _G_degree_14, D_new, G, P, source, t, _changed_25, finch_size(D, 0))
            _D_prev_26 = glam_release!(_D_prev_26, glam_args)
        end
        _changed_25 = glam_release!(_changed_25, glam_args)
        break
    end
    _changed_28 = glam_release!(_changed_28, glam_args)
    _init_arg_4 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_4, D, G, source, ) = kernel_e41500c644874cd2b9249f84742d1f0e(G, D, source, _init_arg_4)
    P = glam_release!(P, glam_args)
    t = glam_release!(t, glam_args)
    I = glam_diagonal(_init_arg_4)
    _init_arg_4 = glam_release!(_init_arg_4, glam_args)
    P = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(I, 1), ))
    _P_argmin_549 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(I, 1), ))
    (D, P, ) = kernel_006fb1797adc40f9983795507ca18453(D, I, G, source, P, _P_argmin_549, finch_size(D, 0), finch_size(I, 1), finch_size(_P_argmin_549, 0))
    _P_argmin_549 = glam_release!(_P_argmin_549, glam_args)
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
