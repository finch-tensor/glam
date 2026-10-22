module Glam_bellman_ford_standard

using Finch

first_arg(x, y...) = x
# Python modes count from the last Julia axis, starting at 0.
finch_size(t, mode) = size(t)[length(size(t)) - mode]

# Transposes the GLAM backend runs outside of Finch kernels.

using SparseArrays

# The transposes the caller provided for this call, each matrix keyed to its
# transpose and each transpose to its matrix. glam_call fills it around the
# driver.
const GLAM_TRANSPOSES = IdDict{Any, Any}()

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

# Free pools of tensors for the GLAM drivers to reuse. A driver acquires the
# tensors its kernels overwrite from the pool of their type, and releases the
# tensors nothing reads again to it. Only the types a driver acquires have a
# pool, and each pool keeps at most GLAM_POOL_CAPACITY tensors, dropping the
# oldest first.
const GLAM_POOL_CAPACITY = 16
const GLAM_POOLS = IdDict{Type, Vector}()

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

# Release tns unless it is one of the arguments the driver was called with,
# or a transpose the caller provided.
function glam_release!(tns, args::Tuple)
    any(arg -> arg === tns, args) && return nothing
    haskey(GLAM_TRANSPOSES, tns) || glam_release!(tns)
    return nothing
end

# block kernel 0
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#177 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#177, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_9f8f76c476284970ad73fae51976a918(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#180 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#180, D, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3d70c62f2be3451a928ecca43c526287(v0,v1,v2,v3,v4)
        v0[identity(v1[] + 1)] := 0.0
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= 0
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= (v3[] < (finch_size(v2,0) - 1))
        return v4,v0,v2,v3
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D#176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#181 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#176, #D_prev#182, #condition#181, D, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v10 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_c711ef712576420bb98d4931b7b102a1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v13)
        v3 .= Inf
        for v14 = 1:v8
            v3[v14] <<Finch.initwrite(Inf)>>= v0[v14]
        end
        v4 .= Inf
        for v15 = 1:v8
            v4[v15] <<Finch.initwrite(Inf)>>= v0[v15]
        end
        v5 .= Inf
        for v16 = 1:v8
            if (v0[v16] != Inf)
                for v17 = 1:v10
                    v5[v17] <<min>>= (v0[v16] + v1[v17,v16])
                end
            end
        end
        v0 .= Inf
        for v18 = 1:v13
            v0[v18] <<Finch.initwrite(Inf)>>= v5[v18]
        end
        v2[] += 1
        v6 .= false
        for v19 = 1:v13
            v6[] |= (v5[v19] != v3[v19])
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= !(v6[])
        return v5,v4,v7,v0,v1,v2
    end
end)

# block kernel 3
# arguments: t :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #condition#180 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#176, #D_prev#182, #condition#180, D, G, t
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8b96087c2e7848dca0a7564d56370260(v0,v1,v2,v3,v4,v5)
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= (v0[] < (finch_size(v1,0) - 1))
        return v2,v3,v5,v4,v1,v0
    end
end)

# block kernel 4
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D#176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#190 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#197 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#193 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#199 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#183 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: #D#176, #D_prev#182, #G_T#190, #G_T#197, #G_degree#193, #G_degree#199, #active#183, D, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_b459cdb739be406b873fa80b93d290ce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        for v24 = 1:v11
            v9[v24] <<Finch.initwrite(Inf)>>= v0[v24]
        end
        v10 .= Inf
        for v25 = 1:v12
            if !isequal(ifelse((v1[v25] != v0[v25]),0,Inf),Inf)
                v10[v25] <<Finch.initwrite(Inf)>>= ifelse((v1[v25] != v0[v25]),0,Inf)
            end
        end
        return v2,v1,v3,v4,v5,v6,v10,v0,v9,v7,v8
    end
end)

# block kernel 5
# arguments: ##active#183_stored#184 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_stored#185 :: FiberTensorFType(ElementLevelFType(fv=0)), #D#176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#190 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#197 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#193 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#199 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #active#183 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #masked_copy#186 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#176, #D_prev#182, #G_T#190, #G_T#197, #G_degree#193, #G_degree#199, #active#183, #masked_copy#186, D, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_eec2a769e8a24f9a830b172f97ca1384(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v0[] <= (0.02 * v1[]))
        return v2,v3,v4,v5,v6,v7,v8,v13,v9,v10,v11,v12
    end
end)

# block kernel 6
# arguments: #active#183 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D#176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#190 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#197 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#193 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#199 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D#176, #D_prev#182, #G_T#190, #G_T#197, #G_degree#193, #G_degree#199, #active#183, D, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
    Finch.@finch_kernel function kernel_48f6a2f7226d4592993a0c381a96f5bf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v11
            if (v0[v24] != Inf)
                v2[v24] := v1[v24]
            end
        end
        return v3,v2,v4,v5,v6,v7,v0,v1,v8,v9,v10
    end
end)

# block kernel 7
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D#176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#190 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#197 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#193 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#199 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #active#183 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #D_prev#182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D#176, #D_prev#182, #G_T#190, #G_T#197, #G_degree#193, #G_degree#199, #active#183, D, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = 1
    Finch.@finch_kernel function kernel_c6bdf804734245a1b6af3d3065032865(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v24 = 1:v11
            v10[v24] <<Finch.initwrite(Inf)>>= v0[v24]
        end
        return v1,v10,v2,v3,v4,v5,v6,v0,v7,v8,v9
    end
end)

# block kernel 8
# arguments: #active#183 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_degree#193 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#190 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#183_stored#191 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#197 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#199 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_degree_sum#192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#194 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#195 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#196 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#176, #D_prev#182, #G_T#190, #G_T#197, #G_degree#193, #G_degree#199, #active#183, #push_pull_condition#196, D, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
    Finch.@finch_kernel function kernel_e17c5bace6314aae908c8b0d99e8544b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= 0.0
        for v29 = 1:v16
            v12[] += ifelse((v0[v29] != Inf),v1[v29],0.0)
        end
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= (min(v3[],finch_size(v4,0)) * (v12[] / max(min(v3[],finch_size(v4,0)),1)))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v13[] <= v14[])
        return v5,v6,v2,v7,v1,v8,v0,v15,v9,v10,v4,v11
    end
end)

# block kernel 9
# arguments: #active#183 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#190 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#197 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#193 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#199 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active_result#187 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#465 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #D#176, #D_prev#182, #G_T#190, #G_T#197, #G_degree#193, #G_degree#199, #active_result#187, D, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_68d01c27a20644108e9e494986f8d5c7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        for v27 = 1:v14
            v12 .= Inf
            for v28 = 1:v13
                v12[] <<min>>= (v0[Finch.follow(v28)] + v1[v28,v27])
            end
            v11[v27] <<min>>= v12[]
        end
        return v2,v3,v1,v4,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 10
# arguments: #active#183 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#190 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#197 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#193 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#199 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active_result#187 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D#176, #D_prev#182, #G_T#190, #G_T#197, #G_degree#193, #G_degree#199, #active_result#187, D, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_6f34956266c8457783529403b02bed08(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v11 .= Inf
        for v26 = 1:v12
            if (v0[v26] != Inf)
                for v27 = 1:v14
                    v11[v27] <<min>>= (v0[v26] + v1[v27,v26])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v11,v8,v9,v1,v10
    end
end)

# block kernel 11
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#199 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #active_result#187 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#197 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#190 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#193 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_degree_sum#198 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#200 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#202 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#176, #D_prev#182, #G_T#190, #G_T#197, #G_degree#193, #G_degree#199, #active_result#187, #push_pull_condition#202, D, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
    Finch.@finch_kernel function kernel_5a71faa284b8402a8c64c5f9f56873c7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= 0.0
        for v28 = 1:v15
            v11[] += ifelse((v0[v28] != Inf),v1[v28],0.0)
        end
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= min(finch_size(v2,0),finch_size(v3,0))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (min(finch_size(v0,0),finch_size(v4,0)) * min(finch_size(v2,0),(v11[] / max(min(finch_size(v0,0),finch_size(v4,0)),1))))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v5,v6,v7,v3,v8,v1,v2,v14,v0,v9,v4,v10
    end
end)

# block kernel 12
# arguments: #active_result#187 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#197 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#190 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#193 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#199 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##D#176_new#188 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#592 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D#176_new#188, #D#176, #D_prev#182, #G_T#190, #G_T#197, #G_degree#193, #G_degree#199, #active_result#187, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_94705fd02cb14a98804461a682beb0fd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        for v27 = 1:v13
            if (v0[v27] != Inf)
                v12 .= Inf
                for v28 = 1:v14
                    v12[] <<min>>= (ifelse((v0[v27] != Inf),0,Inf) + v1[v28] + v2[v28,v27])
                end
                v11[v27] <<min>>= v12[]
            end
        end
        return v11,v3,v4,v5,v2,v6,v7,v0,v8,v9,v10
    end
end)

# block kernel 13
# arguments: #active_result#187 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#190 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#197 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#193 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#199 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##D#176_new#188 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D#176_new#188, #D#176, #D_prev#182, #G_T#190, #G_T#197, #G_degree#193, #G_degree#199, #active_result#187, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_9326a026fc174a978f7abcd82ee5c706(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v26 = 1:v13
            if (v1[v26] != Inf)
                for v27 = 1:v12
                    v11[v27] <<min>>= (ifelse((v0[v27] != Inf),0,Inf) + v1[v26] + v2[v27,v26])
                end
            end
        end
        return v11,v3,v4,v5,v6,v7,v8,v0,v9,v2,v10
    end
end)

# block kernel 14
# arguments: #active_result#187 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D#176_new#188 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D#176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#190 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#197 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#193 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#199 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D#176_merged#189 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#181 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#176, #D_prev#182, #G_T#190, #G_T#197, #G_degree#193, #G_degree#199, #condition#181, D, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_b7fa422e494b4a85bc19ef9efe4ed867(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v27)
        v11 .= Inf
        for v28 = 1:v14
            v11[v28] <<Finch.initwrite(Inf)>>= ifelse((v0[v28] != Inf),v1[v28],v2[v28])
        end
        v2 .= Inf
        for v29 = 1:v27
            v2[v29] <<Finch.initwrite(Inf)>>= v11[v29]
        end
        v3[] += 1
        v12 .= false
        for v30 = 1:v27
            v12[] |= (v11[v30] != v4[v30])
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v5,v6,v7,v8,v9,v13,v11,v10,v3
    end
end)

# block kernel 15
# arguments: t :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#190 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#197 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#193 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#199 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #condition#180 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#176, #D_prev#182, #G_T#190, #G_T#197, #G_degree#193, #G_degree#199, #condition#180, D, G, t
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e892cc2c61484d878898a19ec7092e07(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v0[] < (finch_size(v1,0) - 1))
        return v2,v3,v4,v5,v6,v7,v9,v8,v1,v0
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

function bellman_ford_standard(G, source)
    local _init_arg_177, D, t, _condition_180, D_old, _D_prev_182, _D_176, changed, _condition_181, glam_results, _G_T_190, _G_degree_193, _G_T_197, _G_degree_199, _active_183, __active_183_stored_184, _D_stored_185, _masked_copy_186, __active_183_stored_191, _push_pull_degree_sum_192, _push_pull_cost_194, _push_pull_cost_195, _push_pull_condition_196, _active_result_187, _short_circuit_465, _push_pull_degree_sum_198, _push_pull_cost_200, _push_pull_cost_201, _push_pull_condition_202, __D_176_new_188, _short_circuit_592, __D_176_merged_189
    glam_args = (G, source, )
    _init_arg_177 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_177, G, source, ) = kernel_9f8f76c476284970ad73fae51976a918(G, source, _init_arg_177)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_177[]))), Int(_init_arg_177[])))
    glam_release!(_init_arg_177)
    t = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_180 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_condition_180, D, G, t, ) = kernel_3d70c62f2be3451a928ecca43c526287(D, source, G, t, _condition_180)
    while _condition_180[]
        glam_release!(_condition_180)
        D_old = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _D_prev_182 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _D_176 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_181 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        glam_results = kernel_c711ef712576420bb98d4931b7b102a1(D, G, t, D_old, _D_prev_182, _D_176, changed, _condition_181, finch_size(D, 0), finch_size(G, 1), finch_size(_D_176, 0))
        glam_release!(D_old)
        glam_release!(changed)
        (_D_176, _D_prev_182, _condition_181, D, G, t, ) = glam_results
        if _condition_181[]
            glam_release!(_D_176)
            glam_release!(_D_prev_182)
            glam_release!(_condition_181)
            glam_release!(t)
            break
        else
            glam_release!(_condition_181)
        end
        _condition_180 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_176, _D_prev_182, _condition_180, D, G, t, ) = kernel_8b96087c2e7848dca0a7564d56370260(t, G, _D_176, _D_prev_182, D, _condition_180)
        _G_T_190 = glam_transpose(G)
        _G_degree_193 = glam_out_degree(G)
        _G_T_197 = glam_transpose(G)
        _G_degree_199 = glam_out_degree(G)
        while _condition_180[]
            glam_release!(_condition_180)
            D_old = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
            _active_183 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(D, 0), ))
            (_D_176, _D_prev_182, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, _active_183, D, D_old, G, t, ) = kernel_b459cdb739be406b873fa80b93d290ce(D, _D_prev_182, _D_176, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, G, t, D_old, _active_183, finch_size(D, 0), finch_size(_D_prev_182, 0))
            __active_183_stored_184 = glam_stored(_active_183)
            _D_stored_185 = glam_stored(D)
            _masked_copy_186 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_results = kernel_eec2a769e8a24f9a830b172f97ca1384(__active_183_stored_184, _D_stored_185, _D_176, _D_prev_182, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, _active_183, D, D_old, G, t, _masked_copy_186)
            glam_release!(__active_183_stored_184)
            glam_release!(_D_stored_185)
            (_D_176, _D_prev_182, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, _active_183, _masked_copy_186, D, D_old, G, t, ) = glam_results
            if _masked_copy_186[]
                glam_release!(_masked_copy_186)
                (_D_176, _D_prev_182, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, _active_183, D, D_old, G, t, ) = kernel_48f6a2f7226d4592993a0c381a96f5bf(_active_183, D, _D_prev_182, _D_176, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, D_old, G, t, finch_size(_active_183, 0))
            else
                glam_release!(_D_prev_182)
                glam_release!(_masked_copy_186)
                _D_prev_182 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
                (_D_176, _D_prev_182, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, _active_183, D, D_old, G, t, ) = kernel_c6bdf804734245a1b6af3d3065032865(D, _D_176, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, _active_183, D_old, G, t, _D_prev_182, finch_size(D, 0))
            end
            __active_183_stored_191 = glam_stored(_active_183)
            _push_pull_degree_sum_192 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_cost_194 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _push_pull_cost_195 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_condition_196 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_results = kernel_e17c5bace6314aae908c8b0d99e8544b(_active_183, _G_degree_193, _G_T_190, __active_183_stored_191, G, _D_176, _D_prev_182, _G_T_197, _G_degree_199, D, D_old, t, _push_pull_degree_sum_192, _push_pull_cost_194, _push_pull_cost_195, _push_pull_condition_196, finch_size(_active_183, 0))
            glam_release!(__active_183_stored_191)
            glam_release!(_push_pull_cost_194)
            glam_release!(_push_pull_cost_195)
            glam_release!(_push_pull_degree_sum_192)
            (_D_176, _D_prev_182, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, _active_183, _push_pull_condition_196, D, D_old, G, t, ) = glam_results
            if _push_pull_condition_196[]
                glam_release!(_push_pull_condition_196)
                _active_result_187 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_190, 0), ))
                _short_circuit_465 = Finch.ShortCircuitScalar{Inf, Float64}()
                glam_results = kernel_68d01c27a20644108e9e494986f8d5c7(_active_183, _G_T_190, _D_176, _D_prev_182, _G_T_197, _G_degree_193, _G_degree_199, D, D_old, G, t, _active_result_187, _short_circuit_465, finch_size(_active_183, 0), finch_size(_G_T_190, 0))
                glam_release!(_active_183)
                glam_release!(_short_circuit_465)
                (_D_176, _D_prev_182, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, _active_result_187, D, D_old, G, t, ) = glam_results
            else
                glam_release!(_push_pull_condition_196)
                _active_result_187 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                glam_results = kernel_6f34956266c8457783529403b02bed08(_active_183, G, _D_176, _D_prev_182, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, D, D_old, t, _active_result_187, finch_size(_active_183, 0), finch_size(G, 1))
                glam_release!(_active_183)
                (_D_176, _D_prev_182, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, _active_result_187, D, D_old, G, t, ) = glam_results
            end
            _push_pull_degree_sum_198 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_cost_200 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _push_pull_cost_201 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_condition_202 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_results = kernel_5a71faa284b8402a8c64c5f9f56873c7(D, _G_degree_199, _active_result_187, _G_T_197, G, _D_176, _D_prev_182, _G_T_190, _G_degree_193, D_old, t, _push_pull_degree_sum_198, _push_pull_cost_200, _push_pull_cost_201, _push_pull_condition_202, finch_size(D, 0))
            glam_release!(_push_pull_cost_200)
            glam_release!(_push_pull_cost_201)
            glam_release!(_push_pull_degree_sum_198)
            (_D_176, _D_prev_182, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, _active_result_187, _push_pull_condition_202, D, D_old, G, t, ) = glam_results
            if _push_pull_condition_202[]
                glam_release!(_push_pull_condition_202)
                __D_176_new_188 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_187, 0), ))
                _short_circuit_592 = Finch.ShortCircuitScalar{Inf, Float64}()
                glam_results = kernel_94705fd02cb14a98804461a682beb0fd(_active_result_187, D, _G_T_197, _D_176, _D_prev_182, _G_T_190, _G_degree_193, _G_degree_199, D_old, G, t, __D_176_new_188, _short_circuit_592, finch_size(_active_result_187, 0), finch_size(D, 0))
                glam_release!(_short_circuit_592)
                glam_release!(D)
                (__D_176_new_188, _D_176, _D_prev_182, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, _active_result_187, D_old, G, t, ) = glam_results
            else
                glam_release!(_push_pull_condition_202)
                __D_176_new_188 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_187, 0), ))
                glam_results = kernel_9326a026fc174a978f7abcd82ee5c706(_active_result_187, D, G, _D_176, _D_prev_182, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, D_old, t, __D_176_new_188, finch_size(_active_result_187, 0), finch_size(D, 0))
                glam_release!(D)
                (__D_176_new_188, _D_176, _D_prev_182, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, _active_result_187, D_old, G, t, ) = glam_results
            end
            __D_176_merged_189 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_187, 0), ))
            changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _condition_181 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_results = kernel_b7fa422e494b4a85bc19ef9efe4ed867(_active_result_187, __D_176_new_188, _D_176, t, D_old, _D_prev_182, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, G, __D_176_merged_189, changed, _condition_181, finch_size(_active_result_187, 0), finch_size(__D_176_merged_189, 0))
            glam_release!(__D_176_new_188)
            glam_release!(_active_result_187)
            glam_release!(D_old)
            glam_release!(changed)
            (_D_176, _D_prev_182, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, _condition_181, D, G, t, ) = glam_results
            if _condition_181[]
                glam_release!(_D_176)
                glam_release!(_D_prev_182)
                glam_release!(_G_T_190, glam_args)
                glam_release!(_G_T_197, glam_args)
                glam_release!(_G_degree_193)
                glam_release!(_G_degree_199)
                glam_release!(_condition_181)
                glam_release!(t)
                break
            else
                glam_release!(_condition_181)
            end
            _condition_180 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_176, _D_prev_182, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, _condition_180, D, G, t, ) = kernel_e892cc2c61484d878898a19ec7092e07(t, G, _D_176, _D_prev_182, _G_T_190, _G_T_197, _G_degree_193, _G_degree_199, D, _condition_180)
        end
        glam_release!(_D_176)
        glam_release!(_D_prev_182)
        glam_release!(_G_T_190, glam_args)
        glam_release!(_G_T_197, glam_args)
        glam_release!(_G_degree_193)
        glam_release!(_G_degree_199)
        glam_release!(_condition_180)
        glam_release!(t)
        break
    end
    glam_release!(_condition_180)
    glam_release!(t)
    return (D, )
end

function glam_call(matrices, transposes, args...)
    empty!(GLAM_TRANSPOSES)
    for (A, A_T) in zip(matrices, transposes)
        GLAM_TRANSPOSES[A] = A_T
        GLAM_TRANSPOSES[A_T] = A
    end
    results = bellman_ford_standard(args...)
    empty!(GLAM_TRANSPOSES)
    return results
end

end
