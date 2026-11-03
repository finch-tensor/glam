module Glam_multi_source_sssp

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#2793 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#2794 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#2794, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = 1
        v6 = 1
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_da1b75807b1e435b8b5e65453e1a175c(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v2 .= Inf
        for v11 = 1:v5
            for v12 = 1:v6
                v2[v12,v11] <<Finch.initwrite(Inf)>>= ifelse(v0[v12,v11],0.0,Inf)
            end
        end
        v3 .= true
        for v13 = 1:v7
            for v14 = 1:v8
                v3[] &= (0 <= v1[v14,v13])
            end
        end
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= v3[]
        return v4,v2,v1
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #total#2765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #count#2766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#2777 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#2792 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#2792, #delta#2761, #start#2762, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_c6b8604a5d444f5894bc16e4b798d926(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v2 .= 0.0
        for v12 = 1:v8
            for v13 = 1:v9
                v2[] += ifelse(!isequal(v0[v13,v12],Inf),abs(v0[v13,v12]),0.0)
            end
        end
        v3 .= 0
        for v14 = 1:v8
            for v15 = 1:v9
                v3[] += !isequal(v0[v15,v14],Inf)
            end
        end
        v4 .= 0.0
        v4[] <<Finch.initwrite(0.0)>>= ifelse((v2[] > 0),(v2[] / v3[]),1.0)
        v5 .= Inf
        for v16 = 1:v10
            for v17 = 1:v11
                v5[] <<min>>= v1[v17,v16]
            end
        end
        v6 .= true
        for v18 = 1:v8
            for v19 = 1:v9
                v6[] &= Finch.or(isequal(v0[v19,v18],Inf),!((v4[] <= v0[v19,v18])))
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v6[]
        return v7,v4,v5,v1,v0
    end
end)

# block kernel 2
# arguments: #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2778 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#2779 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2784 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#2778, #condition#2784, #delta#2761, #start#2762, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2d197151aefe40648ca8433860e80642(v0,v1,v2,v3,v4,v5,v6)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 0
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 3
# arguments: #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#2827 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2828 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2780 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2783 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#2763, #G_T#2827, #G_stored#2828, #bucket#2778, #condition#2783, #delta#2761, #hi#2782, #lo#2781, #start#2762, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v13 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_f0e5fb08762742a29bce256464b160f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v18,v19)
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v8 .= 0.0
        v8[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v9 .= Inf
        for v20 = 1:v12
            for v21 = 1:v13
                if !isequal(ifelse(Finch.and((v3[v21,v20] >= v7[]),(v3[v21,v20] < v8[])),v3[v21,v20],Inf),Inf)
                    v9[v21,v20] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v21,v20] >= v7[]),(v3[v21,v20] < v8[])),v3[v21,v20],Inf)
                end
            end
        end
        v10 .= 0
        for v22 = 1:v18
            for v23 = 1:v19
                v10[] += !isequal(v9[v23,v22],Inf)
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v9,v4,v5,v1,v11,v2,v8,v7,v0,v3,v6
    end
end)

# block kernel 4
# arguments: #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#2827 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2828 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#2778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2795 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#2829 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2830 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2831 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2763_prev#2795, #D_frontier#2763, #G_T#2827, #G_stored#2828, #bucket#2778, #delta#2761, #hi#2782, #lo#2781, #push_pull_condition#2831, #start#2762, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_cfef2b1d9bed47e0993a1ff9b67ab6b4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v10 .= Inf
        for v24 = 1:v14
            for v25 = 1:v15
                if !isequal(v0[v25,v24],Inf)
                    v10[v25,v24] <<Finch.initwrite(Inf)>>= v0[v25,v24]
                end
            end
        end
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= (finch_size(v0,0) * finch_size(v1,0))
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= ((finch_size(v0,0) * min(finch_size(v0,1),finch_size(v2,0))) * (v3[] / max(min(finch_size(v0,1),finch_size(v2,0)),1)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v11[] <= v12[])
        return v10,v0,v1,v3,v4,v5,v6,v7,v13,v8,v9,v2
    end
end)

# block kernel 5
# arguments: #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#2827 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2795 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2828 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#2778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#3075 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2763_prev#2795, #D_reached#2764, #G_T#2827, #G_stored#2828, #bucket#2778, #delta#2761, #hi#2782, #lo#2781, #start#2762, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_9512cf375c65452d910386169dff2263(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= Inf
        for v25 = 1:v13
            for v26 = 1:v15
                v12 .= Inf
                for v27 = 1:v14
                    v12[] <<min>>= (v0[Finch.follow(v27),v25] + v1[v27,v26])
                end
                if !isequal(v12[],Inf)
                    v11[v26,v25] <<min>>= v12[]
                end
            end
        end
        return v2,v11,v1,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 6
# arguments: #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2795 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#2827 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2828 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#2778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2763_prev#2795, #D_reached#2764, #G_T#2827, #G_stored#2828, #bucket#2778, #delta#2761, #hi#2782, #lo#2781, #start#2762, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_a7e23c2a516c4da687eb33b1acac7679(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v11 .= Inf
        for v24 = 1:v12
            for v25 = 1:v13
                if !isequal(v0[v25,v24],Inf)
                    for v26 = 1:v15
                        if !isequal((v0[v25,v24] + v1[v26,v25]),Inf)
                            v11[v26,v24] <<min>>= (v0[v25,v24] + v1[v26,v25])
                        end
                    end
                end
            end
        end
        return v2,v11,v3,v4,v5,v6,v7,v8,v9,v10,v1
    end
end)

# block kernel 7
# arguments: #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#2781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2795 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#2827 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2828 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#2778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2780 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2783 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2763_prev#2795, #D_frontier#2763, #D_reached#2764, #G_T#2827, #G_stored#2828, #bucket#2778, #condition#2783, #delta#2761, #hi#2782, #lo#2781, #start#2762, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_efe351b531ef480490d3d7d434ea105b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v24,v25)
        v11 .= Inf
        for v26 = 1:v14
            for v27 = 1:v15
                if !isequal(ifelse(Finch.and(Finch.and((v0[v27,v26] >= v1[]),(v0[v27,v26] < v2[])),!isequal(min(v0[v27,v26],v3[v27,v26]),v3[v27,v26])),v0[v27,v26],Inf),Inf)
                    v11[v27,v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v27,v26] >= v1[]),(v0[v27,v26] < v2[])),!isequal(min(v0[v27,v26],v3[v27,v26]),v3[v27,v26])),v0[v27,v26],Inf)
                end
            end
        end
        for v28 = 1:v14
            for v29 = 1:v15
                v3[v29,v28] <<min>>= v0[v29,v28]
            end
        end
        v12 .= 0
        for v30 = 1:v24
            for v31 = 1:v25
                v12[] += !isequal(v11[v31,v30],Inf)
            end
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        return v4,v11,v0,v5,v6,v7,v13,v8,v2,v1,v9,v3,v10
    end
end)

# block kernel 8
# arguments: ##D_frontier#2763_prev#2795 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#2827 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2828 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#2778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#2796 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#2834 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2836 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2763_prev#2795, #D_frontier#2763, #D_reached#2764, #G_T#2827, #G_stored#2828, #active#2796, #bucket#2778, #delta#2761, #hi#2782, #lo#2781, #push_pull_condition#2836, #start#2762, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_9057703c0dc1478ab0345c697b60fa8e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v28,v29)
        v12 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                if !isequal(ifelse(!isequal(v0[v31,v30],v1[v31,v30]),0,Inf),Inf)
                    v12[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v31,v30],v1[v31,v30]),0,Inf)
                end
            end
        end
        for v32 = 1:v28
            for v33 = 1:v29
                if !isequal(v12[v33,v32],Inf)
                    v0[v33,v32] := v1[v33,v32]
                end
            end
        end
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= (finch_size(v12,0) * finch_size(v2,0))
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= ((finch_size(v12,0) * min(finch_size(v12,1),finch_size(v3,0))) * (v4[] / max(min(finch_size(v12,1),finch_size(v3,0)),1)))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v13[] <= v14[])
        return v0,v1,v5,v2,v4,v12,v6,v7,v8,v9,v15,v10,v11,v3
    end
end)

# block kernel 9
# arguments: #active#2796 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#2827 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2795 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2828 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#2778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#2805 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#3252 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2763_prev#2795, #D_frontier#2763, #D_reached#2764, #G_T#2827, #G_stored#2828, #active_result#2805, #bucket#2778, #delta#2761, #hi#2782, #lo#2781, #start#2762, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.ShortCircuitScalar{Inf, Float64}()
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_3c292c4d2afe40669c96d35bf529608e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v13 .= Inf
        for v31 = 1:v15
            for v32 = 1:v17
                v14 .= Inf
                for v33 = 1:v16
                    v14[] <<min>>= (v0[Finch.follow(v33),v31] + v1[v33,v32])
                end
                if !isequal(v14[],Inf)
                    v13[v32,v31] <<min>>= v14[]
                end
            end
        end
        return v2,v3,v4,v1,v5,v13,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 10
# arguments: #active#2796 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2795 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#2827 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2828 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#2778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2805 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2763_prev#2795, #D_frontier#2763, #D_reached#2764, #G_T#2827, #G_stored#2828, #active_result#2805, #bucket#2778, #delta#2761, #hi#2782, #lo#2781, #start#2762, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_22adcae4923e44ce97f0d8946fd371de(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],Inf)
                    for v32 = 1:v17
                        if !isequal((v0[v31,v30] + v1[v32,v31]),Inf)
                            v13[v32,v30] <<min>>= (v0[v31,v30] + v1[v32,v31])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v13,v7,v8,v9,v10,v11,v12,v1
    end
end)

# block kernel 11
# arguments: #active_result#2805 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#2781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2795 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#2827 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2828 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#2778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#2764_new#2803 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2764_merged#2804 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2780 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2783 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2763_prev#2795, #D_frontier#2763, #D_reached#2764, #G_T#2827, #G_stored#2828, #bucket#2778, #condition#2783, #delta#2761, #hi#2782, #lo#2781, #start#2762, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v19 = 1
        v20 = 1
        v33 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_bbd044da4df84dc6b68ec5cbe97b3831(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v33,v34)
        v13 .= Inf
        for v35 = 1:v17
            for v36 = 1:v20
                if !isequal(v1[v36,v35],Inf)
                    for v37 = 1:v18
                        if !isequal((ifelse(!isequal(v0[Finch.follow(v37),v35],Inf),0,Inf) + v1[v36,v35] + v2[v37,v36]),Inf)
                            v13[v37,v35] <<min>>= (ifelse(!isequal(v0[Finch.follow(v37),v35],Inf),0,Inf) + v1[v36,v35] + v2[v37,v36])
                        end
                    end
                end
            end
        end
        v14 .= Inf
        for v38 = 1:v17
            for v39 = 1:v18
                if !isequal(ifelse(!isequal(v0[v39,v38],Inf),v13[v39,v38],v3[v39,v38]),Inf)
                    v14[v39,v38] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v39,v38],Inf),v13[v39,v38],v3[v39,v38])
                end
            end
        end
        v1 .= Inf
        for v40 = 1:v33
            for v41 = 1:v34
                if !isequal(ifelse(Finch.and(Finch.and((v14[v41,v40] >= v4[]),(v14[v41,v40] < v5[])),!isequal(min(v14[v41,v40],v6[v41,v40]),v6[v41,v40])),v14[v41,v40],Inf),Inf)
                    v1[v41,v40] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v14[v41,v40] >= v4[]),(v14[v41,v40] < v5[])),!isequal(min(v14[v41,v40],v6[v41,v40]),v6[v41,v40])),v14[v41,v40],Inf)
                end
            end
        end
        for v42 = 1:v33
            for v43 = 1:v34
                v6[v43,v42] <<min>>= v14[v43,v42]
            end
        end
        v15 .= 0
        for v44 = 1:v19
            for v45 = 1:v20
                v15[] += !isequal(v1[v45,v44],Inf)
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v7,v1,v14,v8,v9,v10,v16,v11,v5,v4,v12,v6,v2
    end
end)

# block kernel 12
# arguments: #bucket#2778 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2827 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2828 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#2779 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2784 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_T#2827, #G_stored#2828, #bucket#2778, #condition#2784, #delta#2761, #start#2762, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_6d97f50f34ed48cb9241015f2db3fe26(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v0[] += 1
        v7 .= 0
        for v15 = 1:v9
            for v16 = 1:v10
                v7[] += Finch.and((v1[v16,v15] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v16,v15],Inf))
            end
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v4,v5,v0,v8,v3,v2,v1,v6
    end
end)

# block kernel 13
# arguments: #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#2786 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2791 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#2774, #G_L#2771, #bucket#2785, #condition#2791, #delta#2761, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_1eb5f781b2f643c38a65742395f66c86(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v4 .= Inf
        for v17 = 1:v9
            for v18 = 1:v10
                if !isequal(ifelse(!((v0[] <= v1[v18,v17])),v1[v18,v17],Inf),Inf)
                    v4[v18,v17] <<Finch.initwrite(Inf)>>= ifelse(!((v0[] <= v1[v18,v17])),v1[v18,v17],Inf)
                end
            end
        end
        v5 .= Inf
        for v19 = 1:v9
            for v20 = 1:v10
                if !isequal(ifelse((v0[] <= v1[v20,v19]),v1[v20,v19],Inf),Inf)
                    v5[v20,v19] <<Finch.initwrite(Inf)>>= ifelse((v0[] <= v1[v20,v19]),v1[v20,v19],Inf)
                end
            end
        end
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= 0
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v5,v4,v6,v8,v0,v2,v3
    end
end)

# block kernel 14
# arguments: #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2787 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2790 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#2763, #G_H#2774, #G_L#2771, #bucket#2785, #condition#2790, #delta#2761, #hi#2789, #lo#2788, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_f0417565d3324f4ba17602aa05446ece(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v19 = 1:v11
            for v20 = 1:v12
                if !isequal(ifelse(Finch.and((v3[v20,v19] >= v6[]),(v3[v20,v19] < v7[])),v3[v20,v19],Inf),Inf)
                    v8[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v20,v19] >= v6[]),(v3[v20,v19] < v7[])),v3[v20,v19],Inf)
                end
            end
        end
        v9 .= 0
        for v21 = 1:v17
            for v22 = 1:v18
                v9[] += !isequal(v8[v22,v21],Inf)
            end
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        return v8,v4,v5,v1,v10,v2,v7,v6,v0,v3
    end
end)

# block kernel 15
# arguments: #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#2763_prev#2797 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2787 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2790 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2763_prev#2797, #D_frontier#2763, #D_reached#2764, #G_H#2774, #G_L#2771, #bucket#2785, #condition#2790, #delta#2761, #hi#2789, #lo#2788, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v16 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_8472537943f84577a339fa96d2ee4a66(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v21,v22,v23,v24)
        v10 .= Inf
        for v25 = 1:v21
            for v26 = 1:v22
                if !isequal(v9[v26,v25],Inf)
                    for v27 = 1:v16
                        if !isequal((v9[v26,v25] + v1[v27,v26]),Inf)
                            v10[v27,v25] <<min>>= (v9[v26,v25] + v1[v27,v26])
                        end
                    end
                end
            end
        end
        v0 .= Inf
        for v28 = 1:v23
            for v29 = 1:v24
                if !isequal(ifelse(Finch.and(Finch.and((v10[v29,v28] >= v2[]),(v10[v29,v28] < v3[])),!isequal(min(v10[v29,v28],v4[v29,v28]),v4[v29,v28])),v10[v29,v28],Inf),Inf)
                    v0[v29,v28] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v10[v29,v28] >= v2[]),(v10[v29,v28] < v3[])),!isequal(min(v10[v29,v28],v4[v29,v28]),v4[v29,v28])),v10[v29,v28],Inf)
                end
            end
        end
        for v30 = 1:v23
            for v31 = 1:v24
                v4[v31,v30] <<min>>= v10[v31,v30]
            end
        end
        v11 .= 0
        for v32 = 1:v13
            for v33 = 1:v14
                v11[] += !isequal(v0[v33,v32],Inf)
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v9,v0,v10,v5,v1,v6,v12,v7,v3,v2,v8,v4
    end
end)

# block kernel 16
# arguments: ##D_frontier#2763_prev#2797 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_T#2837 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_stored#2838 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#2798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#2839 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2841 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2763_prev#2797, ##G_L#2771_T#2837, ##G_L#2771_stored#2838, #D_frontier#2763, #D_reached#2764, #G_H#2774, #G_L#2771, #active#2798, #bucket#2785, #delta#2761, #hi#2789, #lo#2788, #push_pull_condition#2841, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v31 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_53b400de02854394a352c31579aeec6a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v31,v32)
        v13 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                if !isequal(ifelse(!isequal(v0[v34,v33],v1[v34,v33]),0,Inf),Inf)
                    v13[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v34,v33],v1[v34,v33]),0,Inf)
                end
            end
        end
        for v35 = 1:v31
            for v36 = 1:v32
                if !isequal(v13[v36,v35],Inf)
                    v0[v36,v35] := v1[v36,v35]
                end
            end
        end
        v14 .= 0
        v14[] <<Finch.initwrite(0)>>= (finch_size(v13,0) * finch_size(v2,0))
        v15 .= 0.0
        v15[] <<Finch.initwrite(0.0)>>= ((finch_size(v13,0) * min(finch_size(v13,1),finch_size(v3,0))) * (v4[] / max(min(finch_size(v13,1),finch_size(v3,0)),1)))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v14[] <= v15[])
        return v0,v2,v4,v1,v5,v6,v3,v13,v7,v8,v9,v10,v16,v11,v12
    end
end)

# block kernel 17
# arguments: #active#2798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_T#2837 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2797 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_stored#2838 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2818 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#3590 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2763_prev#2797, ##G_L#2771_T#2837, ##G_L#2771_stored#2838, #D_frontier#2763, #D_reached#2764, #G_H#2774, #G_L#2771, #active_result#2818, #bucket#2785, #delta#2761, #hi#2789, #lo#2788, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.ShortCircuitScalar{Inf, Float64}()
        v16 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_07d5c599c2a84510865dd405daf45c4c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v14 .= Inf
        for v34 = 1:v16
            for v35 = 1:v18
                v15 .= Inf
                for v36 = 1:v17
                    v15[] <<min>>= (v0[Finch.follow(v36),v34] + v1[v36,v35])
                end
                if !isequal(v15[],Inf)
                    v14[v35,v34] <<min>>= v15[]
                end
            end
        end
        return v2,v1,v3,v4,v5,v6,v7,v14,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 18
# arguments: #active#2798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2797 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_T#2837 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_stored#2838 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2818 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2763_prev#2797, ##G_L#2771_T#2837, ##G_L#2771_stored#2838, #D_frontier#2763, #D_reached#2764, #G_H#2774, #G_L#2771, #active_result#2818, #bucket#2785, #delta#2761, #hi#2789, #lo#2788, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_0a8624cb17f44e14adfe6dfd4c39f98f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= Inf
        for v33 = 1:v15
            for v34 = 1:v16
                if !isequal(v0[v34,v33],Inf)
                    for v35 = 1:v18
                        if !isequal((v0[v34,v33] + v1[v35,v34]),Inf)
                            v14[v35,v33] <<min>>= (v0[v34,v33] + v1[v35,v34])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v14,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 19
# arguments: #active_result#2818 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#2788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2797 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_T#2837 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_stored#2838 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#2764_new#2816 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2764_merged#2817 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2787 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2790 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2763_prev#2797, ##G_L#2771_T#2837, ##G_L#2771_stored#2838, #D_frontier#2763, #D_reached#2764, #G_H#2774, #G_L#2771, #bucket#2785, #condition#2790, #delta#2761, #hi#2789, #lo#2788, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v20 = 1
        v21 = 1
        v36 = 1
        v37 = 1
    Finch.@finch_kernel function kernel_0b4b3ac32f5e431786c3fe422d6c558f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v36,v37)
        v14 .= Inf
        for v38 = 1:v18
            for v39 = 1:v21
                if !isequal(v1[v39,v38],Inf)
                    for v40 = 1:v19
                        if !isequal((ifelse(!isequal(v0[Finch.follow(v40),v38],Inf),0,Inf) + v1[v39,v38] + v2[v40,v39]),Inf)
                            v14[v40,v38] <<min>>= (ifelse(!isequal(v0[Finch.follow(v40),v38],Inf),0,Inf) + v1[v39,v38] + v2[v40,v39])
                        end
                    end
                end
            end
        end
        v15 .= Inf
        for v41 = 1:v18
            for v42 = 1:v19
                if !isequal(ifelse(!isequal(v0[v42,v41],Inf),v14[v42,v41],v3[v42,v41]),Inf)
                    v15[v42,v41] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v42,v41],Inf),v14[v42,v41],v3[v42,v41])
                end
            end
        end
        v1 .= Inf
        for v43 = 1:v36
            for v44 = 1:v37
                if !isequal(ifelse(Finch.and(Finch.and((v15[v44,v43] >= v4[]),(v15[v44,v43] < v5[])),!isequal(min(v15[v44,v43],v6[v44,v43]),v6[v44,v43])),v15[v44,v43],Inf),Inf)
                    v1[v44,v43] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v15[v44,v43] >= v4[]),(v15[v44,v43] < v5[])),!isequal(min(v15[v44,v43],v6[v44,v43]),v6[v44,v43])),v15[v44,v43],Inf)
                end
            end
        end
        for v45 = 1:v36
            for v46 = 1:v37
                v6[v46,v45] <<min>>= v15[v46,v45]
            end
        end
        v16 .= 0
        for v47 = 1:v20
            for v48 = 1:v21
                v16[] += !isequal(v1[v48,v47],Inf)
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        return v7,v8,v9,v1,v15,v10,v2,v11,v17,v12,v5,v4,v13,v6
    end
end)

# block kernel 20
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#2788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#2786 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2791 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2763_prev#2799, #D_reached#2764, #G_H#2774, #G_L#2771, #bucket#2785, #condition#2791, #delta#2761, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v13 = 1
        v15 = 1
        v18 = 1
        v19 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_82f8f5fd44f74ee79ec032e7d8f1de26(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v18,v19,v20,v21)
        v8 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                if !isequal(ifelse(Finch.and((v0[v23,v22] >= v1[]),(v0[v23,v22] < v2[])),v0[v23,v22],Inf),Inf)
                    v8[v23,v22] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v23,v22] >= v1[]),(v0[v23,v22] < v2[])),v0[v23,v22],Inf)
                end
            end
        end
        v9 .= Inf
        for v24 = 1:v18
            for v25 = 1:v19
                if !isequal(v8[v25,v24],Inf)
                    for v26 = 1:v15
                        if !isequal((v8[v25,v24] + v3[v26,v25]),Inf)
                            v9[v26,v24] <<min>>= (v8[v25,v24] + v3[v26,v25])
                        end
                    end
                end
            end
        end
        for v27 = 1:v20
            for v28 = 1:v21
                v0[v28,v27] <<min>>= v9[v28,v27]
            end
        end
        v4[] += 1
        v10 .= 0
        for v29 = 1:v12
            for v30 = 1:v13
                v10[] += Finch.and((v0[v30,v29] >= (v5[] + (v4[] * v6[]))),!isequal(v0[v30,v29],Inf))
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v8,v9,v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 21
# arguments: #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2799 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_T#2852 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_stored#2853 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2771_T#2842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_stored#2843 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2787 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2790 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2763_prev#2799, ##G_H#2774_T#2852, ##G_H#2774_stored#2853, ##G_L#2771_T#2842, ##G_L#2771_stored#2843, #D_frontier#2763, #D_reached#2764, #G_H#2774, #G_L#2771, #bucket#2785, #condition#2790, #delta#2761, #hi#2789, #lo#2788, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v31 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_42741a303239466e99c6fc0c7afcab44(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v31,v32)
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v14 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                if !isequal(ifelse(Finch.and((v3[v34,v33] >= v12[]),(v3[v34,v33] < v13[])),v3[v34,v33],Inf),Inf)
                    v14[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v34,v33] >= v12[]),(v3[v34,v33] < v13[])),v3[v34,v33],Inf)
                end
            end
        end
        v15 .= 0
        for v35 = 1:v31
            for v36 = 1:v32
                v15[] += !isequal(v14[v36,v35],Inf)
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v4,v5,v6,v7,v8,v14,v9,v10,v11,v1,v16,v2,v13,v12,v0,v3
    end
end)

# block kernel 22
# arguments: #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_T#2842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_stored#2843 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_frontier#2763_prev#2799 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_T#2852 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_stored#2853 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2797 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#2844 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2845 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2846 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2763_prev#2797, ##D_frontier#2763_prev#2799, ##G_H#2774_T#2852, ##G_H#2774_stored#2853, ##G_L#2771_T#2842, ##G_L#2771_stored#2843, #D_frontier#2763, #G_H#2774, #G_L#2771, #bucket#2785, #delta#2761, #hi#2789, #lo#2788, #push_pull_condition#2846, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_d9641bc2faa54a99a379932421eccee4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v14 .= Inf
        for v34 = 1:v18
            for v35 = 1:v19
                if !isequal(v0[v35,v34],Inf)
                    v14[v35,v34] <<Finch.initwrite(Inf)>>= v0[v35,v34]
                end
            end
        end
        v15 .= 0
        v15[] <<Finch.initwrite(0)>>= (finch_size(v0,0) * finch_size(v1,0))
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= ((finch_size(v0,0) * min(finch_size(v0,1),finch_size(v2,0))) * (v3[] / max(min(finch_size(v0,1),finch_size(v2,0)),1)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v15[] <= v16[])
        return v14,v4,v5,v6,v1,v3,v0,v7,v2,v8,v9,v10,v11,v17,v12,v13
    end
end)

# block kernel 23
# arguments: #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_T#2842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2797 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2799 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_T#2852 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_stored#2853 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2771_stored#2843 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#3932 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2763_prev#2797, ##D_frontier#2763_prev#2799, ##G_H#2774_T#2852, ##G_H#2774_stored#2853, ##G_L#2771_T#2842, ##G_L#2771_stored#2843, #D_reached#2764, #G_H#2774, #G_L#2771, #bucket#2785, #delta#2761, #hi#2789, #lo#2788, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.ShortCircuitScalar{Inf, Float64}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_4e2d503878fe44c1b36cb2d1c76581bd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= Inf
        for v35 = 1:v17
            for v36 = 1:v19
                v16 .= Inf
                for v37 = 1:v18
                    v16[] <<min>>= (v0[Finch.follow(v37),v35] + v1[v37,v36])
                end
                if !isequal(v16[],Inf)
                    v15[v36,v35] <<min>>= v16[]
                end
            end
        end
        return v2,v3,v4,v5,v1,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 24
# arguments: #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2797 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2799 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_T#2852 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_stored#2853 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2771_T#2842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_stored#2843 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2763_prev#2797, ##D_frontier#2763_prev#2799, ##G_H#2774_T#2852, ##G_H#2774_stored#2853, ##G_L#2771_T#2842, ##G_L#2771_stored#2843, #D_reached#2764, #G_H#2774, #G_L#2771, #bucket#2785, #delta#2761, #hi#2789, #lo#2788, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_8d2562479b8a44cfb8d666cda154a23e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                if !isequal(v0[v35,v34],Inf)
                    for v36 = 1:v19
                        if !isequal((v0[v35,v34] + v1[v36,v35]),Inf)
                            v15[v36,v34] <<min>>= (v0[v35,v34] + v1[v36,v35])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v15,v8,v1,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 25
# arguments: #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#2788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2797 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2799 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_T#2852 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_stored#2853 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2771_T#2842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_stored#2843 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2787 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2790 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2763_prev#2797, ##D_frontier#2763_prev#2799, ##G_H#2774_T#2852, ##G_H#2774_stored#2853, ##G_L#2771_T#2842, ##G_L#2771_stored#2843, #D_frontier#2763, #D_reached#2764, #G_H#2774, #G_L#2771, #bucket#2785, #condition#2790, #delta#2761, #hi#2789, #lo#2788, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v34 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_27bd3e2f60b54b22ada353f7c587632f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v34,v35)
        v15 .= Inf
        for v36 = 1:v18
            for v37 = 1:v19
                if !isequal(ifelse(Finch.and(Finch.and((v0[v37,v36] >= v1[]),(v0[v37,v36] < v2[])),!isequal(min(v0[v37,v36],v3[v37,v36]),v3[v37,v36])),v0[v37,v36],Inf),Inf)
                    v15[v37,v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v37,v36] >= v1[]),(v0[v37,v36] < v2[])),!isequal(min(v0[v37,v36],v3[v37,v36]),v3[v37,v36])),v0[v37,v36],Inf)
                end
            end
        end
        for v38 = 1:v18
            for v39 = 1:v19
                v3[v39,v38] <<min>>= v0[v39,v38]
            end
        end
        v16 .= 0
        for v40 = 1:v34
            for v41 = 1:v35
                v16[] += !isequal(v15[v41,v40],Inf)
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        return v4,v5,v6,v7,v8,v9,v15,v0,v10,v11,v12,v17,v13,v2,v1,v14,v3
    end
end)

# block kernel 26
# arguments: ##D_frontier#2763_prev#2797 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_T#2842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_stored#2843 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_frontier#2763_prev#2799 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_T#2852 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_stored#2853 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#2798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#2849 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2850 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2851 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2763_prev#2797, ##D_frontier#2763_prev#2799, ##G_H#2774_T#2852, ##G_H#2774_stored#2853, ##G_L#2771_T#2842, ##G_L#2771_stored#2843, #D_frontier#2763, #D_reached#2764, #G_H#2774, #G_L#2771, #active#2798, #bucket#2785, #delta#2761, #hi#2789, #lo#2788, #push_pull_condition#2851, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_c3d8cd1208554fb49d613d385a73adef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v38,v39)
        v16 .= Inf
        for v40 = 1:v20
            for v41 = 1:v21
                if !isequal(ifelse(!isequal(v0[v41,v40],v1[v41,v40]),0,Inf),Inf)
                    v16[v41,v40] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v41,v40],v1[v41,v40]),0,Inf)
                end
            end
        end
        for v42 = 1:v38
            for v43 = 1:v39
                if !isequal(v16[v43,v42],Inf)
                    v0[v43,v42] := v1[v43,v42]
                end
            end
        end
        v17 .= 0
        v17[] <<Finch.initwrite(0)>>= (finch_size(v16,0) * finch_size(v2,0))
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= ((finch_size(v16,0) * min(finch_size(v16,1),finch_size(v3,0))) * (v4[] / max(min(finch_size(v16,1),finch_size(v3,0)),1)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v17[] <= v18[])
        return v0,v5,v6,v7,v2,v4,v1,v8,v9,v3,v16,v10,v11,v12,v13,v19,v14,v15
    end
end)

# block kernel 27
# arguments: #active#2798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_T#2842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2797 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2799 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_T#2852 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_stored#2853 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2771_stored#2843 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#4165 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2763_prev#2797, ##D_frontier#2763_prev#2799, ##G_H#2774_T#2852, ##G_H#2774_stored#2853, ##G_L#2771_T#2842, ##G_L#2771_stored#2843, #D_frontier#2763, #D_reached#2764, #G_H#2774, #G_L#2771, #active_result#2810, #bucket#2785, #delta#2761, #hi#2789, #lo#2788, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.ShortCircuitScalar{Inf, Float64}()
        v19 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_0f77b48c8b894ddd8709469c247c4e38(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v17 .= Inf
        for v41 = 1:v19
            for v42 = 1:v21
                v18 .= Inf
                for v43 = 1:v20
                    v18[] <<min>>= (v0[Finch.follow(v43),v41] + v1[v43,v42])
                end
                if !isequal(v18[],Inf)
                    v17[v42,v41] <<min>>= v18[]
                end
            end
        end
        return v2,v3,v4,v5,v1,v6,v7,v8,v9,v10,v17,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 28
# arguments: #active#2798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2797 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2799 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_T#2852 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_stored#2853 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2771_T#2842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_stored#2843 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2763_prev#2797, ##D_frontier#2763_prev#2799, ##G_H#2774_T#2852, ##G_H#2774_stored#2853, ##G_L#2771_T#2842, ##G_L#2771_stored#2843, #D_frontier#2763, #D_reached#2764, #G_H#2774, #G_L#2771, #active_result#2810, #bucket#2785, #delta#2761, #hi#2789, #lo#2788, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = 1
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_901561b003e044c9928f3e3d53b8b6a1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v17 .= Inf
        for v40 = 1:v18
            for v41 = 1:v19
                if !isequal(v0[v41,v40],Inf)
                    for v42 = 1:v21
                        if !isequal((v0[v41,v40] + v1[v42,v41]),Inf)
                            v17[v42,v40] <<min>>= (v0[v41,v40] + v1[v42,v41])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v17,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 29
# arguments: #active_result#2810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#2788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2797 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2799 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_T#2852 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_stored#2853 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2771_T#2842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_stored#2843 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#2764_new#2808 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2764_merged#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2787 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2790 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2763_prev#2797, ##D_frontier#2763_prev#2799, ##G_H#2774_T#2852, ##G_H#2774_stored#2853, ##G_L#2771_T#2842, ##G_L#2771_stored#2843, #D_frontier#2763, #D_reached#2764, #G_H#2774, #G_L#2771, #bucket#2785, #condition#2790, #delta#2761, #hi#2789, #lo#2788, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v22 = 1
        v23 = 1
        v24 = 1
        v43 = 1
        v44 = 1
    Finch.@finch_kernel function kernel_1a8bd1d163b64435b343d36472fdf0eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v43,v44)
        v17 .= Inf
        for v45 = 1:v21
            for v46 = 1:v24
                if !isequal(v1[v46,v45],Inf)
                    for v47 = 1:v22
                        if !isequal((ifelse(!isequal(v0[Finch.follow(v47),v45],Inf),0,Inf) + v1[v46,v45] + v2[v47,v46]),Inf)
                            v17[v47,v45] <<min>>= (ifelse(!isequal(v0[Finch.follow(v47),v45],Inf),0,Inf) + v1[v46,v45] + v2[v47,v46])
                        end
                    end
                end
            end
        end
        v18 .= Inf
        for v48 = 1:v21
            for v49 = 1:v22
                if !isequal(ifelse(!isequal(v0[v49,v48],Inf),v17[v49,v48],v3[v49,v48]),Inf)
                    v18[v49,v48] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v49,v48],Inf),v17[v49,v48],v3[v49,v48])
                end
            end
        end
        v1 .= Inf
        for v50 = 1:v43
            for v51 = 1:v44
                if !isequal(ifelse(Finch.and(Finch.and((v18[v51,v50] >= v4[]),(v18[v51,v50] < v5[])),!isequal(min(v18[v51,v50],v6[v51,v50]),v6[v51,v50])),v18[v51,v50],Inf),Inf)
                    v1[v51,v50] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v18[v51,v50] >= v4[]),(v18[v51,v50] < v5[])),!isequal(min(v18[v51,v50],v6[v51,v50]),v6[v51,v50])),v18[v51,v50],Inf)
                end
            end
        end
        for v52 = 1:v43
            for v53 = 1:v44
                v6[v53,v52] <<min>>= v18[v53,v52]
            end
        end
        v19 .= 0
        for v54 = 1:v23
            for v55 = 1:v24
                v19[] += !isequal(v1[v55,v54],Inf)
            end
        end
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v19[] > 0)
        return v7,v8,v9,v10,v11,v12,v1,v18,v13,v2,v14,v20,v15,v5,v4,v16,v6
    end
end)

# block kernel 30
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#2788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2763_prev#2799 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_T#2852 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_stored#2853 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2771_T#2842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_stored#2843 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#2800 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#2854 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2855 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2856 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2763_prev#2799, ##G_H#2774_T#2852, ##G_H#2774_stored#2853, ##G_L#2771_T#2842, ##G_L#2771_stored#2843, #D_frontier#2763, #D_reached#2764, #G_H#2774, #G_L#2771, #active#2800, #bucket#2785, #delta#2761, #push_pull_condition#2856, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v35 = 1
        v36 = 1
    Finch.@finch_kernel function kernel_19b34983d69f4727a6e1c2476d80bbfa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v35,v36)
        v14 .= Inf
        for v37 = 1:v19
            for v38 = 1:v20
                if !isequal(ifelse(Finch.and((v0[v38,v37] >= v1[]),(v0[v38,v37] < v2[])),v0[v38,v37],Inf),Inf)
                    v14[v38,v37] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v38,v37] >= v1[]),(v0[v38,v37] < v2[])),v0[v38,v37],Inf)
                end
            end
        end
        v15 .= Inf
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(ifelse(!isequal(v3[v40,v39],v14[v40,v39]),0,Inf),Inf)
                    v15[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v3[v40,v39],v14[v40,v39]),0,Inf)
                end
            end
        end
        for v41 = 1:v35
            for v42 = 1:v36
                if !isequal(v15[v42,v41],Inf)
                    v3[v42,v41] := v14[v42,v41]
                end
            end
        end
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= (finch_size(v15,0) * finch_size(v4,0))
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= ((finch_size(v15,0) * min(finch_size(v15,1),finch_size(v5,0))) * (v6[] / max(min(finch_size(v15,1),finch_size(v5,0)),1)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v16[] <= v17[])
        return v3,v4,v6,v7,v8,v14,v9,v5,v10,v15,v11,v12,v18,v13,v0
    end
end)

# block kernel 31
# arguments: #active#2800 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_T#2852 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2799 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_stored#2853 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2771_T#2842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_stored#2843 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2815 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#4367 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2763_prev#2799, ##G_H#2774_T#2852, ##G_H#2774_stored#2853, ##G_L#2771_T#2842, ##G_L#2771_stored#2843, #D_frontier#2763, #D_reached#2764, #G_H#2774, #G_L#2771, #active_result#2815, #bucket#2785, #delta#2761, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.ShortCircuitScalar{Inf, Float64}()
        v16 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_c0752d08c0734db3aec911b956b6c696(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v14 .= Inf
        for v36 = 1:v16
            for v37 = 1:v18
                v15 .= Inf
                for v38 = 1:v17
                    v15[] <<min>>= (v0[Finch.follow(v38),v36] + v1[v38,v37])
                end
                if !isequal(v15[],Inf)
                    v14[v37,v36] <<min>>= v15[]
                end
            end
        end
        return v2,v1,v3,v4,v5,v6,v7,v8,v9,v14,v10,v11,v12,v13
    end
end)

# block kernel 32
# arguments: #active#2800 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2763_prev#2799 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_T#2852 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_stored#2853 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2771_T#2842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_stored#2843 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2815 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2763_prev#2799, ##G_H#2774_T#2852, ##G_H#2774_stored#2853, ##G_L#2771_T#2842, ##G_L#2771_stored#2843, #D_frontier#2763, #D_reached#2764, #G_H#2774, #G_L#2771, #active_result#2815, #bucket#2785, #delta#2761, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_d32ab0010e2548b3a2d0e8d0bc0b2883(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= Inf
        for v35 = 1:v15
            for v36 = 1:v16
                if !isequal(v0[v36,v35],Inf)
                    for v37 = 1:v18
                        if !isequal((v0[v36,v35] + v1[v37,v36]),Inf)
                            v14[v37,v35] <<min>>= (v0[v36,v35] + v1[v37,v36])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v14,v10,v11,v12,v13
    end
end)

# block kernel 33
# arguments: #active_result#2815 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2763 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2764 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#2785 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#2762 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2763_prev#2799 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_T#2852 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2774_stored#2853 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2771_T#2842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2771_stored#2843 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#2771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2764_new#2813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2764_merged#2814 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#2786 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2791 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2763_prev#2799, ##G_H#2774_T#2852, ##G_H#2774_stored#2853, ##G_L#2771_T#2842, ##G_L#2771_stored#2843, #D_reached#2764, #G_H#2774, #G_L#2771, #bucket#2785, #condition#2791, #delta#2761, #start#2762, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v21 = 1
        v26 = 1
        v27 = 1
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_5cd316ed297a462a9e0a05f023b3a698(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v26,v27,v38,v39)
        v14 .= Inf
        for v40 = 1:v18
            for v41 = 1:v21
                if !isequal(v1[v41,v40],Inf)
                    for v42 = 1:v19
                        if !isequal((ifelse(!isequal(v0[Finch.follow(v42),v40],Inf),0,Inf) + v1[v41,v40] + v2[v42,v41]),Inf)
                            v14[v42,v40] <<min>>= (ifelse(!isequal(v0[Finch.follow(v42),v40],Inf),0,Inf) + v1[v41,v40] + v2[v42,v41])
                        end
                    end
                end
            end
        end
        v15 .= Inf
        for v43 = 1:v18
            for v44 = 1:v19
                if !isequal(ifelse(!isequal(v0[v44,v43],Inf),v14[v44,v43],v3[v44,v43]),Inf)
                    v15[v44,v43] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v44,v43],Inf),v14[v44,v43],v3[v44,v43])
                end
            end
        end
        for v45 = 1:v38
            for v46 = 1:v39
                v4[v46,v45] <<min>>= v15[v46,v45]
            end
        end
        v5[] += 1
        v16 .= 0
        for v47 = 1:v26
            for v48 = 1:v27
                v16[] += Finch.and((v4[v48,v47] >= (v6[] + (v5[] * v7[]))),!isequal(v4[v48,v47],Inf))
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        return v8,v9,v10,v11,v12,v15,v2,v13,v5,v17,v7,v6,v4
    end
end)

# block kernel 34
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#2863 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2864 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2863, #init_arg#2864, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_f807edcc58604662b21deebf01e7bd33(v0,v1,v2,v3)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v3,v0,v1
    end
end)

# block kernel 35
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#2861 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#2861, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4bdff94681944f81bb5b4e886efcc456(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 36
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#2859 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2860 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#2801, #init_arg#2859, #init_arg#2860, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = 1
        v7 = 1
        v9 = 1
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_1fb1c3b7d0a640eaa1cfe208d40a2b5e(v0,v1,v2,v3,v4,v5,v6,v7,v9,v12,v13)
        v2 .= Inf
        for v14 = 1:v6
            for v15 = 1:v7
                v2[v15,v14] <<Finch.initwrite(Inf)>>= v0[v15,v14]
            end
        end
        v3 .= Inf
        for v16 = 1:v6
            for v17 = 1:v7
                if !isequal(v0[v17,v16],Inf)
                    for v18 = 1:v9
                        v3[v18,v16] <<min>>= (v0[v17,v16] + v1[v18,v17])
                    end
                end
            end
        end
        for v19 = 1:v12
            for v20 = 1:v13
                v0[v20,v19] <<min>>= v3[v20,v19]
            end
        end
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v4,v5,v0,v3,v1
    end
end)

# block kernel 37
# arguments: #D_prev#2801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#2857 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#2801, #changed#2857, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_01912655a6a843cb80245c1d5fa729a3(v0,v1,v2,v3,v4)
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= true
        return v0,v4,v1,v2,v3
    end
end)

# block kernel 38
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2858 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#2802 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#2823 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#2824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#2857 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#2801, #changed#2857, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
        v11 = 1
        v12 = 1
        v14 = 1
        v15 = 1
        v16 = 1
        v19 = 1
        v20 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_8827d5c0fa2a4335b2bcf266a48dc425(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v15,v16,v19,v20,v23,v24)
        v4 .= Inf
        for v25 = 1:v9
            for v26 = 1:v10
                v4[v26,v25] <<Finch.initwrite(Inf)>>= v0[v26,v25]
            end
        end
        v5 .= Inf
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(ifelse(!isequal(v1[v28,v27],v0[v28,v27]),0,Inf),Inf)
                    v5[v28,v27] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v1[v28,v27],v0[v28,v27]),0,Inf)
                end
            end
        end
        for v29 = 1:v19
            for v30 = 1:v20
                if !isequal(v5[v30,v29],Inf)
                    v1[v30,v29] := v0[v30,v29]
                end
            end
        end
        v6 .= Inf
        for v31 = 1:v19
            for v32 = 1:v20
                if !isequal(v5[v32,v31],Inf)
                    if !isequal(v0[v32,v31],Inf)
                        for v33 = 1:v14
                            v6[v33,v31] <<min>>= (ifelse(!isequal(v5[v32,v31],Inf),0,Inf) + v0[v32,v31] + v2[v33,v32])
                        end
                    end
                end
            end
        end
        v7 .= Inf
        for v34 = 1:v15
            for v35 = 1:v16
                v7[v35,v34] <<Finch.initwrite(Inf)>>= min(v3[v35,v34],v6[v35,v34])
            end
        end
        for v36 = 1:v23
            for v37 = 1:v24
                v0[v37,v36] <<min>>= v7[v37,v36]
            end
        end
        v8 .= false
        for v38 = 1:v9
            for v39 = 1:v10
                v8[] |= !isequal(v0[v39,v38],v4[v39,v38])
            end
        end
        return v1,v8,v0,v7,v2
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(true, fill(Bool(true), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(Inf, fill(Float64(Inf), 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_2793, _condition_2794, _total_2765, _count_2766, _delta_2761, _start_2762, _ok_2777, _condition_2792, _bucket_2778, _remaining_2779, _condition_2784, _G_T_2827, _G_stored_2828, _lo_2781, _hi_2782, _D_frontier_2763, _count_2780, _condition_2783, __D_frontier_2763_prev_2795, _push_pull_cost_2829, _push_pull_cost_2830, _push_pull_condition_2831, _D_reached_2764, _short_circuit_3075, _active_2796, _push_pull_cost_2834, _push_pull_cost_2835, _push_pull_condition_2836, _active_result_2805, _short_circuit_3252, __D_reached_2764_new_2803, __D_reached_2764_merged_2804, _G_L_2771, _G_H_2774, _bucket_2785, _remaining_2786, _condition_2791, _lo_2788, _hi_2789, _count_2787, _condition_2790, __D_frontier_2763_prev_2797, __G_L_2771_T_2837, __G_L_2771_stored_2838, _active_2798, _push_pull_cost_2839, _push_pull_cost_2840, _push_pull_condition_2841, _active_result_2818, _short_circuit_3590, __D_reached_2764_new_2816, __D_reached_2764_merged_2817, __D_frontier_2763_prev_2799, __G_L_2771_T_2842, __G_L_2771_stored_2843, __G_H_2774_T_2852, __G_H_2774_stored_2853, _push_pull_cost_2844, _push_pull_cost_2845, _push_pull_condition_2846, _short_circuit_3932, _push_pull_cost_2849, _push_pull_cost_2850, _push_pull_condition_2851, _active_result_2810, _short_circuit_4165, __D_reached_2764_new_2808, __D_reached_2764_merged_2809, _active_2800, _push_pull_cost_2854, _push_pull_cost_2855, _push_pull_condition_2856, _active_result_2815, _short_circuit_4367, __D_reached_2764_new_2813, __D_reached_2764_merged_2814, _init_arg_2863, _init_arg_2864, _changed_2861, _D_prev_2801, D_new, _init_arg_2859, _init_arg_2860, _changed_2857, _D_prev_2858, _active_2802, _D_new_new_2823, _D_new_merged_2824
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_2793 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_2794 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_2794, D, G, ) = kernel_da1b75807b1e435b8b5e65453e1a175c(S, G, D, _ok_2793, _condition_2794, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_2793 = glam_release!(_ok_2793, glam_args)
    if _condition_2794[]
        _condition_2794 = glam_release!(_condition_2794, glam_args)
        _total_2765 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_2766 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _delta_2761 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_2762 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _ok_2777 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_2792 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_2792, _delta_2761, _start_2762, D, G, ) = kernel_c6b8604a5d444f5894bc16e4b798d926(G, D, _total_2765, _count_2766, _delta_2761, _start_2762, _ok_2777, _condition_2792, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1))
        _count_2766 = glam_release!(_count_2766, glam_args)
        _ok_2777 = glam_release!(_ok_2777, glam_args)
        _total_2765 = glam_release!(_total_2765, glam_args)
        if _condition_2792[]
            _condition_2792 = glam_release!(_condition_2792, glam_args)
            _bucket_2778 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_2779 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_2784 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_2778, _condition_2784, _delta_2761, _start_2762, D, G, ) = kernel_2d197151aefe40648ca8433860e80642(_delta_2761, _start_2762, D, G, _bucket_2778, _remaining_2779, _condition_2784)
            _remaining_2779 = glam_release!(_remaining_2779, glam_args)
            _G_T_2827 = glam_transpose(G)
            _G_stored_2828 = glam_stored(G)
            while _condition_2784[]
                _condition_2784 = glam_release!(_condition_2784, glam_args)
                _lo_2781 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_2782 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_2763 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _count_2780 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_2783 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_2763, _G_T_2827, _G_stored_2828, _bucket_2778, _condition_2783, _delta_2761, _hi_2782, _lo_2781, _start_2762, D, G, ) = kernel_f0e5fb08762742a29bce256464b160f4(_start_2762, _bucket_2778, _delta_2761, D, _G_T_2827, _G_stored_2828, G, _lo_2781, _hi_2782, _D_frontier_2763, _count_2780, _condition_2783, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1))
                _count_2780 = glam_release!(_count_2780, glam_args)
                while _condition_2783[]
                    _condition_2783 = glam_release!(_condition_2783, glam_args)
                    __D_frontier_2763_prev_2795 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1), ))
                    _push_pull_cost_2829 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_2830 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_2831 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2763_prev_2795, _D_frontier_2763, _G_T_2827, _G_stored_2828, _bucket_2778, _delta_2761, _hi_2782, _lo_2781, _push_pull_condition_2831, _start_2762, D, G, ) = kernel_cfef2b1d9bed47e0993a1ff9b67ab6b4(_D_frontier_2763, _G_T_2827, G, _G_stored_2828, _bucket_2778, _delta_2761, _hi_2782, _lo_2781, _start_2762, D, __D_frontier_2763_prev_2795, _push_pull_cost_2829, _push_pull_cost_2830, _push_pull_condition_2831, finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1))
                    _push_pull_cost_2829 = glam_release!(_push_pull_cost_2829, glam_args)
                    _push_pull_cost_2830 = glam_release!(_push_pull_cost_2830, glam_args)
                    if _push_pull_condition_2831[]
                        _push_pull_condition_2831 = glam_release!(_push_pull_condition_2831, glam_args)
                        _D_reached_2764 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_2763, 0), finch_size(_G_T_2827, 0), ))
                        _short_circuit_3075 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_2763_prev_2795, _D_reached_2764, _G_T_2827, _G_stored_2828, _bucket_2778, _delta_2761, _hi_2782, _lo_2781, _start_2762, D, G, ) = kernel_9512cf375c65452d910386169dff2263(_D_frontier_2763, _G_T_2827, __D_frontier_2763_prev_2795, _G_stored_2828, _bucket_2778, _delta_2761, _hi_2782, _lo_2781, _start_2762, D, G, _D_reached_2764, _short_circuit_3075, finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1), finch_size(_G_T_2827, 0))
                        _D_frontier_2763 = glam_release!(_D_frontier_2763, glam_args)
                        _short_circuit_3075 = glam_release!(_short_circuit_3075, glam_args)
                    else
                        _push_pull_condition_2831 = glam_release!(_push_pull_condition_2831, glam_args)
                        _D_reached_2764 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_2763, 0), finch_size(G, 1), ))
                        (__D_frontier_2763_prev_2795, _D_reached_2764, _G_T_2827, _G_stored_2828, _bucket_2778, _delta_2761, _hi_2782, _lo_2781, _start_2762, D, G, ) = kernel_a7e23c2a516c4da687eb33b1acac7679(_D_frontier_2763, G, __D_frontier_2763_prev_2795, _G_T_2827, _G_stored_2828, _bucket_2778, _delta_2761, _hi_2782, _lo_2781, _start_2762, D, _D_reached_2764, finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1), finch_size(G, 1))
                        _D_frontier_2763 = glam_release!(_D_frontier_2763, glam_args)
                    end
                    _D_frontier_2763 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_reached_2764, 0), finch_size(_D_reached_2764, 1), ))
                    _count_2780 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_2783 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2763_prev_2795, _D_frontier_2763, _D_reached_2764, _G_T_2827, _G_stored_2828, _bucket_2778, _condition_2783, _delta_2761, _hi_2782, _lo_2781, _start_2762, D, G, ) = kernel_efe351b531ef480490d3d7d434ea105b(_D_reached_2764, _lo_2781, _hi_2782, D, __D_frontier_2763_prev_2795, _G_T_2827, _G_stored_2828, _bucket_2778, _delta_2761, _start_2762, G, _D_frontier_2763, _count_2780, _condition_2783, finch_size(_D_reached_2764, 0), finch_size(_D_reached_2764, 1), finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1))
                    _count_2780 = glam_release!(_count_2780, glam_args)
                    while _condition_2783[]
                        _condition_2783 = glam_release!(_condition_2783, glam_args)
                        _active_2796 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_frontier_2763_prev_2795, 0), finch_size(__D_frontier_2763_prev_2795, 1), ))
                        _push_pull_cost_2834 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2835 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_2836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_2763_prev_2795, _D_frontier_2763, _D_reached_2764, _G_T_2827, _G_stored_2828, _active_2796, _bucket_2778, _delta_2761, _hi_2782, _lo_2781, _push_pull_condition_2836, _start_2762, D, G, ) = kernel_9057703c0dc1478ab0345c697b60fa8e(__D_frontier_2763_prev_2795, _D_frontier_2763, _G_T_2827, G, _G_stored_2828, _D_reached_2764, _bucket_2778, _delta_2761, _hi_2782, _lo_2781, _start_2762, D, _active_2796, _push_pull_cost_2834, _push_pull_cost_2835, _push_pull_condition_2836, finch_size(__D_frontier_2763_prev_2795, 0), finch_size(__D_frontier_2763_prev_2795, 1), finch_size(_active_2796, 0), finch_size(_active_2796, 1))
                        _push_pull_cost_2834 = glam_release!(_push_pull_cost_2834, glam_args)
                        _push_pull_cost_2835 = glam_release!(_push_pull_cost_2835, glam_args)
                        if _push_pull_condition_2836[]
                            _push_pull_condition_2836 = glam_release!(_push_pull_condition_2836, glam_args)
                            _active_result_2805 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_2796, 0), finch_size(_G_T_2827, 0), ))
                            _short_circuit_3252 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_2763_prev_2795, _D_frontier_2763, _D_reached_2764, _G_T_2827, _G_stored_2828, _active_result_2805, _bucket_2778, _delta_2761, _hi_2782, _lo_2781, _start_2762, D, G, ) = kernel_3c292c4d2afe40669c96d35bf529608e(_active_2796, _G_T_2827, __D_frontier_2763_prev_2795, _D_frontier_2763, _D_reached_2764, _G_stored_2828, _bucket_2778, _delta_2761, _hi_2782, _lo_2781, _start_2762, D, G, _active_result_2805, _short_circuit_3252, finch_size(_active_2796, 0), finch_size(_active_2796, 1), finch_size(_G_T_2827, 0))
                            _active_2796 = glam_release!(_active_2796, glam_args)
                            _short_circuit_3252 = glam_release!(_short_circuit_3252, glam_args)
                        else
                            _push_pull_condition_2836 = glam_release!(_push_pull_condition_2836, glam_args)
                            _active_result_2805 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_2796, 0), finch_size(G, 1), ))
                            (__D_frontier_2763_prev_2795, _D_frontier_2763, _D_reached_2764, _G_T_2827, _G_stored_2828, _active_result_2805, _bucket_2778, _delta_2761, _hi_2782, _lo_2781, _start_2762, D, G, ) = kernel_22adcae4923e44ce97f0d8946fd371de(_active_2796, G, __D_frontier_2763_prev_2795, _D_frontier_2763, _D_reached_2764, _G_T_2827, _G_stored_2828, _bucket_2778, _delta_2761, _hi_2782, _lo_2781, _start_2762, D, _active_result_2805, finch_size(_active_2796, 0), finch_size(_active_2796, 1), finch_size(G, 1))
                            _active_2796 = glam_release!(_active_2796, glam_args)
                        end
                        __D_reached_2764_new_2803 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2805, 0), finch_size(_active_result_2805, 1), ))
                        __D_reached_2764_merged_2804 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2805, 0), finch_size(_active_result_2805, 1), ))
                        _count_2780 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _condition_2783 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_2764, glam_args)
                        (__D_frontier_2763_prev_2795, _D_frontier_2763, _D_reached_2764, _G_T_2827, _G_stored_2828, _bucket_2778, _condition_2783, _delta_2761, _hi_2782, _lo_2781, _start_2762, D, G, ) = kernel_bbd044da4df84dc6b68ec5cbe97b3831(_active_result_2805, _D_frontier_2763, G, _D_reached_2764, _lo_2781, _hi_2782, D, __D_frontier_2763_prev_2795, _G_T_2827, _G_stored_2828, _bucket_2778, _delta_2761, _start_2762, __D_reached_2764_new_2803, __D_reached_2764_merged_2804, _count_2780, _condition_2783, finch_size(_active_result_2805, 0), finch_size(_active_result_2805, 1), finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1), finch_size(__D_reached_2764_merged_2804, 0), finch_size(__D_reached_2764_merged_2804, 1))
                        __D_reached_2764_new_2803 = glam_release!(__D_reached_2764_new_2803, glam_args)
                        _active_result_2805 = glam_release!(_active_result_2805, glam_args)
                        _count_2780 = glam_release!(_count_2780, glam_args)
                    end
                    _condition_2783 = glam_release!(_condition_2783, glam_args)
                    break
                end
                _condition_2783 = glam_release!(_condition_2783, glam_args)
                _remaining_2779 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_2784 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_T_2827, _G_stored_2828, _bucket_2778, _condition_2784, _delta_2761, _start_2762, D, G, ) = kernel_6d97f50f34ed48cb9241015f2db3fe26(_bucket_2778, D, _start_2762, _delta_2761, _G_T_2827, _G_stored_2828, G, _remaining_2779, _condition_2784, finch_size(D, 0), finch_size(D, 1))
                _D_frontier_2763 = glam_release!(_D_frontier_2763, glam_args)
                _hi_2782 = glam_release!(_hi_2782, glam_args)
                _lo_2781 = glam_release!(_lo_2781, glam_args)
                _remaining_2779 = glam_release!(_remaining_2779, glam_args)
            end
            _condition_2784 = glam_release!(_condition_2784, glam_args)
            _G_T_2827 = glam_release!(_G_T_2827, glam_args)
            _G_stored_2828 = glam_release!(_G_stored_2828, glam_args)
            _bucket_2778 = glam_release!(_bucket_2778, glam_args)
            _delta_2761 = glam_release!(_delta_2761, glam_args)
            _start_2762 = glam_release!(_start_2762, glam_args)
        else
            _condition_2792 = glam_release!(_condition_2792, glam_args)
            _G_L_2771 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_2774 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_2785 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_2786 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_2791 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_2774, _G_L_2771, _bucket_2785, _condition_2791, _delta_2761, _start_2762, D, ) = kernel_1eb5f781b2f643c38a65742395f66c86(_delta_2761, G, _start_2762, D, _G_L_2771, _G_H_2774, _bucket_2785, _remaining_2786, _condition_2791, finch_size(G, 0), finch_size(G, 1))
            _remaining_2786 = glam_release!(_remaining_2786, glam_args)
            while _condition_2791[]
                _condition_2791 = glam_release!(_condition_2791, glam_args)
                _lo_2788 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_2789 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_2763 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _count_2787 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_2790 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_2763, _G_H_2774, _G_L_2771, _bucket_2785, _condition_2790, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, ) = kernel_f0417565d3324f4ba17602aa05446ece(_start_2762, _bucket_2785, _delta_2761, D, _G_H_2774, _G_L_2771, _lo_2788, _hi_2789, _D_frontier_2763, _count_2787, _condition_2790, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1))
                _count_2787 = glam_release!(_count_2787, glam_args)
                while _condition_2790[]
                    _condition_2790 = glam_release!(_condition_2790, glam_args)
                    __D_frontier_2763_prev_2797 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1), ))
                    _D_reached_2764 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1), ))
                    _count_2787 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_2790 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_frontier_2763_prev_2797, _D_frontier_2763 = _D_frontier_2763, __D_frontier_2763_prev_2797
                    (__D_frontier_2763_prev_2797, _D_frontier_2763, _D_reached_2764, _G_H_2774, _G_L_2771, _bucket_2785, _condition_2790, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, ) = kernel_8472537943f84577a339fa96d2ee4a66(_D_frontier_2763, _G_L_2771, _lo_2788, _hi_2789, D, _G_H_2774, _bucket_2785, _delta_2761, _start_2762, __D_frontier_2763_prev_2797, _D_reached_2764, _count_2787, _condition_2790, finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1), finch_size(_G_L_2771, 1), finch_size(__D_frontier_2763_prev_2797, 0), finch_size(__D_frontier_2763_prev_2797, 1), finch_size(_D_reached_2764, 0), finch_size(_D_reached_2764, 1))
                    _count_2787 = glam_release!(_count_2787, glam_args)
                    __G_L_2771_T_2837 = glam_transpose(_G_L_2771)
                    __G_L_2771_stored_2838 = glam_stored(_G_L_2771)
                    while _condition_2790[]
                        _condition_2790 = glam_release!(_condition_2790, glam_args)
                        _active_2798 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_frontier_2763_prev_2797, 0), finch_size(__D_frontier_2763_prev_2797, 1), ))
                        _push_pull_cost_2839 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2840 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_2841 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_2763_prev_2797, __G_L_2771_T_2837, __G_L_2771_stored_2838, _D_frontier_2763, _D_reached_2764, _G_H_2774, _G_L_2771, _active_2798, _bucket_2785, _delta_2761, _hi_2789, _lo_2788, _push_pull_condition_2841, _start_2762, D, ) = kernel_53b400de02854394a352c31579aeec6a(__D_frontier_2763_prev_2797, _D_frontier_2763, __G_L_2771_T_2837, _G_L_2771, __G_L_2771_stored_2838, _D_reached_2764, _G_H_2774, _bucket_2785, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, _active_2798, _push_pull_cost_2839, _push_pull_cost_2840, _push_pull_condition_2841, finch_size(__D_frontier_2763_prev_2797, 0), finch_size(__D_frontier_2763_prev_2797, 1), finch_size(_active_2798, 0), finch_size(_active_2798, 1))
                        _push_pull_cost_2839 = glam_release!(_push_pull_cost_2839, glam_args)
                        _push_pull_cost_2840 = glam_release!(_push_pull_cost_2840, glam_args)
                        if _push_pull_condition_2841[]
                            _push_pull_condition_2841 = glam_release!(_push_pull_condition_2841, glam_args)
                            _active_result_2818 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_2798, 0), finch_size(__G_L_2771_T_2837, 0), ))
                            _short_circuit_3590 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_2763_prev_2797, __G_L_2771_T_2837, __G_L_2771_stored_2838, _D_frontier_2763, _D_reached_2764, _G_H_2774, _G_L_2771, _active_result_2818, _bucket_2785, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, ) = kernel_07d5c599c2a84510865dd405daf45c4c(_active_2798, __G_L_2771_T_2837, __D_frontier_2763_prev_2797, __G_L_2771_stored_2838, _D_frontier_2763, _D_reached_2764, _G_H_2774, _G_L_2771, _bucket_2785, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, _active_result_2818, _short_circuit_3590, finch_size(_active_2798, 0), finch_size(_active_2798, 1), finch_size(__G_L_2771_T_2837, 0))
                            _active_2798 = glam_release!(_active_2798, glam_args)
                            _short_circuit_3590 = glam_release!(_short_circuit_3590, glam_args)
                        else
                            _push_pull_condition_2841 = glam_release!(_push_pull_condition_2841, glam_args)
                            _active_result_2818 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_2798, 0), finch_size(_G_L_2771, 1), ))
                            (__D_frontier_2763_prev_2797, __G_L_2771_T_2837, __G_L_2771_stored_2838, _D_frontier_2763, _D_reached_2764, _G_H_2774, _G_L_2771, _active_result_2818, _bucket_2785, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, ) = kernel_0a8624cb17f44e14adfe6dfd4c39f98f(_active_2798, _G_L_2771, __D_frontier_2763_prev_2797, __G_L_2771_T_2837, __G_L_2771_stored_2838, _D_frontier_2763, _D_reached_2764, _G_H_2774, _bucket_2785, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, _active_result_2818, finch_size(_active_2798, 0), finch_size(_active_2798, 1), finch_size(_G_L_2771, 1))
                            _active_2798 = glam_release!(_active_2798, glam_args)
                        end
                        __D_reached_2764_new_2816 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2818, 0), finch_size(_active_result_2818, 1), ))
                        __D_reached_2764_merged_2817 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2818, 0), finch_size(_active_result_2818, 1), ))
                        _count_2787 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _condition_2790 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_2764, glam_args)
                        (__D_frontier_2763_prev_2797, __G_L_2771_T_2837, __G_L_2771_stored_2838, _D_frontier_2763, _D_reached_2764, _G_H_2774, _G_L_2771, _bucket_2785, _condition_2790, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, ) = kernel_0b4b3ac32f5e431786c3fe422d6c558f(_active_result_2818, _D_frontier_2763, _G_L_2771, _D_reached_2764, _lo_2788, _hi_2789, D, __D_frontier_2763_prev_2797, __G_L_2771_T_2837, __G_L_2771_stored_2838, _G_H_2774, _bucket_2785, _delta_2761, _start_2762, __D_reached_2764_new_2816, __D_reached_2764_merged_2817, _count_2787, _condition_2790, finch_size(_active_result_2818, 0), finch_size(_active_result_2818, 1), finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1), finch_size(__D_reached_2764_merged_2817, 0), finch_size(__D_reached_2764_merged_2817, 1))
                        __D_reached_2764_new_2816 = glam_release!(__D_reached_2764_new_2816, glam_args)
                        _active_result_2818 = glam_release!(_active_result_2818, glam_args)
                        _count_2787 = glam_release!(_count_2787, glam_args)
                    end
                    _condition_2790 = glam_release!(_condition_2790, glam_args)
                    break
                end
                _condition_2790 = glam_release!(_condition_2790, glam_args)
                _D_frontier_2763 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_2764 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_2786 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_2791 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_2763_prev_2799, _D_reached_2764, _G_H_2774, _G_L_2771, _bucket_2785, _condition_2791, _delta_2761, _start_2762, D, ) = kernel_82f8f5fd44f74ee79ec032e7d8f1de26(D, _lo_2788, _hi_2789, _G_H_2774, _bucket_2785, _start_2762, _delta_2761, _G_L_2771, _D_frontier_2763, _D_reached_2764, _remaining_2786, _condition_2791, finch_size(D, 0), finch_size(D, 1), finch_size(_G_H_2774, 1), finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1), finch_size(_D_reached_2764, 0), finch_size(_D_reached_2764, 1))
                _hi_2789 = glam_release!(_hi_2789, glam_args)
                _lo_2788 = glam_release!(_lo_2788, glam_args)
                _remaining_2786 = glam_release!(_remaining_2786, glam_args)
                __G_L_2771_T_2842 = glam_transpose(_G_L_2771)
                __G_L_2771_stored_2843 = glam_stored(_G_L_2771)
                __G_H_2774_T_2852 = glam_transpose(_G_H_2774)
                __G_H_2774_stored_2853 = glam_stored(_G_H_2774)
                while _condition_2791[]
                    _condition_2791 = glam_release!(_condition_2791, glam_args)
                    _lo_2788 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_2789 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_frontier_2763 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_2787 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_2790 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _D_frontier_2763, _D_reached_2764, _G_H_2774, _G_L_2771, _bucket_2785, _condition_2790, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, ) = kernel_42741a303239466e99c6fc0c7afcab44(_start_2762, _bucket_2785, _delta_2761, D, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _D_reached_2764, _G_H_2774, _G_L_2771, _lo_2788, _hi_2789, _D_frontier_2763, _count_2787, _condition_2790, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1))
                    _count_2787 = glam_release!(_count_2787, glam_args)
                    while _condition_2790[]
                        _condition_2790 = glam_release!(_condition_2790, glam_args)
                        __D_frontier_2763_prev_2797 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1), ))
                        _push_pull_cost_2844 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2845 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_2846 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_2763_prev_2797, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _D_frontier_2763, _G_H_2774, _G_L_2771, _bucket_2785, _delta_2761, _hi_2789, _lo_2788, _push_pull_condition_2846, _start_2762, D, ) = kernel_d9641bc2faa54a99a379932421eccee4(_D_frontier_2763, __G_L_2771_T_2842, _G_L_2771, __G_L_2771_stored_2843, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, _G_H_2774, _bucket_2785, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, __D_frontier_2763_prev_2797, _push_pull_cost_2844, _push_pull_cost_2845, _push_pull_condition_2846, finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1))
                        _D_reached_2764 = glam_release!(_D_reached_2764, glam_args)
                        _push_pull_cost_2844 = glam_release!(_push_pull_cost_2844, glam_args)
                        _push_pull_cost_2845 = glam_release!(_push_pull_cost_2845, glam_args)
                        if _push_pull_condition_2846[]
                            _push_pull_condition_2846 = glam_release!(_push_pull_condition_2846, glam_args)
                            _D_reached_2764 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_2763, 0), finch_size(__G_L_2771_T_2842, 0), ))
                            _short_circuit_3932 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_2763_prev_2797, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _D_reached_2764, _G_H_2774, _G_L_2771, _bucket_2785, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, ) = kernel_4e2d503878fe44c1b36cb2d1c76581bd(_D_frontier_2763, __G_L_2771_T_2842, __D_frontier_2763_prev_2797, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_stored_2843, _G_H_2774, _G_L_2771, _bucket_2785, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, _D_reached_2764, _short_circuit_3932, finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1), finch_size(__G_L_2771_T_2842, 0))
                            _D_frontier_2763 = glam_release!(_D_frontier_2763, glam_args)
                            _short_circuit_3932 = glam_release!(_short_circuit_3932, glam_args)
                        else
                            _push_pull_condition_2846 = glam_release!(_push_pull_condition_2846, glam_args)
                            _D_reached_2764 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_2763, 0), finch_size(_G_L_2771, 1), ))
                            (__D_frontier_2763_prev_2797, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _D_reached_2764, _G_H_2774, _G_L_2771, _bucket_2785, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, ) = kernel_8d2562479b8a44cfb8d666cda154a23e(_D_frontier_2763, _G_L_2771, __D_frontier_2763_prev_2797, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _G_H_2774, _bucket_2785, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, _D_reached_2764, finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1), finch_size(_G_L_2771, 1))
                            _D_frontier_2763 = glam_release!(_D_frontier_2763, glam_args)
                        end
                        _D_frontier_2763 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_reached_2764, 0), finch_size(_D_reached_2764, 1), ))
                        _count_2787 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _condition_2790 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_2763_prev_2797, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _D_frontier_2763, _D_reached_2764, _G_H_2774, _G_L_2771, _bucket_2785, _condition_2790, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, ) = kernel_27bd3e2f60b54b22ada353f7c587632f(_D_reached_2764, _lo_2788, _hi_2789, D, __D_frontier_2763_prev_2797, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _G_H_2774, _G_L_2771, _bucket_2785, _delta_2761, _start_2762, _D_frontier_2763, _count_2787, _condition_2790, finch_size(_D_reached_2764, 0), finch_size(_D_reached_2764, 1), finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1))
                        _count_2787 = glam_release!(_count_2787, glam_args)
                        while _condition_2790[]
                            _condition_2790 = glam_release!(_condition_2790, glam_args)
                            _active_2798 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_frontier_2763_prev_2797, 0), finch_size(__D_frontier_2763_prev_2797, 1), ))
                            _push_pull_cost_2849 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            _push_pull_cost_2850 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            _push_pull_condition_2851 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_frontier_2763_prev_2797, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _D_frontier_2763, _D_reached_2764, _G_H_2774, _G_L_2771, _active_2798, _bucket_2785, _delta_2761, _hi_2789, _lo_2788, _push_pull_condition_2851, _start_2762, D, ) = kernel_c3d8cd1208554fb49d613d385a73adef(__D_frontier_2763_prev_2797, _D_frontier_2763, __G_L_2771_T_2842, _G_L_2771, __G_L_2771_stored_2843, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, _D_reached_2764, _G_H_2774, _bucket_2785, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, _active_2798, _push_pull_cost_2849, _push_pull_cost_2850, _push_pull_condition_2851, finch_size(__D_frontier_2763_prev_2797, 0), finch_size(__D_frontier_2763_prev_2797, 1), finch_size(_active_2798, 0), finch_size(_active_2798, 1))
                            _push_pull_cost_2849 = glam_release!(_push_pull_cost_2849, glam_args)
                            _push_pull_cost_2850 = glam_release!(_push_pull_cost_2850, glam_args)
                            if _push_pull_condition_2851[]
                                _push_pull_condition_2851 = glam_release!(_push_pull_condition_2851, glam_args)
                                _active_result_2810 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_2798, 0), finch_size(__G_L_2771_T_2842, 0), ))
                                _short_circuit_4165 = Finch.ShortCircuitScalar{Inf, Float64}()
                                (__D_frontier_2763_prev_2797, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _D_frontier_2763, _D_reached_2764, _G_H_2774, _G_L_2771, _active_result_2810, _bucket_2785, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, ) = kernel_0f77b48c8b894ddd8709469c247c4e38(_active_2798, __G_L_2771_T_2842, __D_frontier_2763_prev_2797, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_stored_2843, _D_frontier_2763, _D_reached_2764, _G_H_2774, _G_L_2771, _bucket_2785, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, _active_result_2810, _short_circuit_4165, finch_size(_active_2798, 0), finch_size(_active_2798, 1), finch_size(__G_L_2771_T_2842, 0))
                                _active_2798 = glam_release!(_active_2798, glam_args)
                                _short_circuit_4165 = glam_release!(_short_circuit_4165, glam_args)
                            else
                                _push_pull_condition_2851 = glam_release!(_push_pull_condition_2851, glam_args)
                                _active_result_2810 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_2798, 0), finch_size(_G_L_2771, 1), ))
                                (__D_frontier_2763_prev_2797, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _D_frontier_2763, _D_reached_2764, _G_H_2774, _G_L_2771, _active_result_2810, _bucket_2785, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, ) = kernel_901561b003e044c9928f3e3d53b8b6a1(_active_2798, _G_L_2771, __D_frontier_2763_prev_2797, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _D_frontier_2763, _D_reached_2764, _G_H_2774, _bucket_2785, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, _active_result_2810, finch_size(_active_2798, 0), finch_size(_active_2798, 1), finch_size(_G_L_2771, 1))
                                _active_2798 = glam_release!(_active_2798, glam_args)
                            end
                            __D_reached_2764_new_2808 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2810, 0), finch_size(_active_result_2810, 1), ))
                            __D_reached_2764_merged_2809 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2810, 0), finch_size(_active_result_2810, 1), ))
                            _count_2787 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            _condition_2790 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            glam_release!(_D_reached_2764, glam_args)
                            (__D_frontier_2763_prev_2797, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _D_frontier_2763, _D_reached_2764, _G_H_2774, _G_L_2771, _bucket_2785, _condition_2790, _delta_2761, _hi_2789, _lo_2788, _start_2762, D, ) = kernel_1a8bd1d163b64435b343d36472fdf0eb(_active_result_2810, _D_frontier_2763, _G_L_2771, _D_reached_2764, _lo_2788, _hi_2789, D, __D_frontier_2763_prev_2797, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _G_H_2774, _bucket_2785, _delta_2761, _start_2762, __D_reached_2764_new_2808, __D_reached_2764_merged_2809, _count_2787, _condition_2790, finch_size(_active_result_2810, 0), finch_size(_active_result_2810, 1), finch_size(_D_frontier_2763, 0), finch_size(_D_frontier_2763, 1), finch_size(__D_reached_2764_merged_2809, 0), finch_size(__D_reached_2764_merged_2809, 1))
                            __D_reached_2764_new_2808 = glam_release!(__D_reached_2764_new_2808, glam_args)
                            _active_result_2810 = glam_release!(_active_result_2810, glam_args)
                            _count_2787 = glam_release!(_count_2787, glam_args)
                        end
                        _condition_2790 = glam_release!(_condition_2790, glam_args)
                        break
                    end
                    _condition_2790 = glam_release!(_condition_2790, glam_args)
                    _D_frontier_2763 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_2800 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _push_pull_cost_2854 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_2855 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_2856 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _D_frontier_2763, _D_reached_2764, _G_H_2774, _G_L_2771, _active_2800, _bucket_2785, _delta_2761, _push_pull_condition_2856, _start_2762, D, ) = kernel_19b34983d69f4727a6e1c2476d80bbfa(D, _lo_2788, _hi_2789, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, _G_H_2774, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _D_reached_2764, _G_L_2771, _bucket_2785, _delta_2761, _start_2762, _D_frontier_2763, _active_2800, _push_pull_cost_2854, _push_pull_cost_2855, _push_pull_condition_2856, finch_size(D, 0), finch_size(D, 1), finch_size(__D_frontier_2763_prev_2799, 0), finch_size(__D_frontier_2763_prev_2799, 1), finch_size(_active_2800, 0), finch_size(_active_2800, 1))
                    _hi_2789 = glam_release!(_hi_2789, glam_args)
                    _lo_2788 = glam_release!(_lo_2788, glam_args)
                    _push_pull_cost_2854 = glam_release!(_push_pull_cost_2854, glam_args)
                    _push_pull_cost_2855 = glam_release!(_push_pull_cost_2855, glam_args)
                    if _push_pull_condition_2856[]
                        _push_pull_condition_2856 = glam_release!(_push_pull_condition_2856, glam_args)
                        _active_result_2815 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_2800, 0), finch_size(__G_H_2774_T_2852, 0), ))
                        _short_circuit_4367 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _D_frontier_2763, _D_reached_2764, _G_H_2774, _G_L_2771, _active_result_2815, _bucket_2785, _delta_2761, _start_2762, D, ) = kernel_c0752d08c0734db3aec911b956b6c696(_active_2800, __G_H_2774_T_2852, __D_frontier_2763_prev_2799, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _D_frontier_2763, _D_reached_2764, _G_H_2774, _G_L_2771, _bucket_2785, _delta_2761, _start_2762, D, _active_result_2815, _short_circuit_4367, finch_size(_active_2800, 0), finch_size(_active_2800, 1), finch_size(__G_H_2774_T_2852, 0))
                        _active_2800 = glam_release!(_active_2800, glam_args)
                        _short_circuit_4367 = glam_release!(_short_circuit_4367, glam_args)
                    else
                        _push_pull_condition_2856 = glam_release!(_push_pull_condition_2856, glam_args)
                        _active_result_2815 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_2800, 0), finch_size(_G_H_2774, 1), ))
                        (__D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _D_frontier_2763, _D_reached_2764, _G_H_2774, _G_L_2771, _active_result_2815, _bucket_2785, _delta_2761, _start_2762, D, ) = kernel_d32ab0010e2548b3a2d0e8d0bc0b2883(_active_2800, _G_H_2774, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _D_frontier_2763, _D_reached_2764, _G_L_2771, _bucket_2785, _delta_2761, _start_2762, D, _active_result_2815, finch_size(_active_2800, 0), finch_size(_active_2800, 1), finch_size(_G_H_2774, 1))
                        _active_2800 = glam_release!(_active_2800, glam_args)
                    end
                    __D_reached_2764_new_2813 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2815, 0), finch_size(_active_result_2815, 1), ))
                    __D_reached_2764_merged_2814 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2815, 0), finch_size(_active_result_2815, 1), ))
                    _remaining_2786 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_2791 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(_D_reached_2764, glam_args)
                    (__D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _D_reached_2764, _G_H_2774, _G_L_2771, _bucket_2785, _condition_2791, _delta_2761, _start_2762, D, ) = kernel_5cd316ed297a462a9e0a05f023b3a698(_active_result_2815, _D_frontier_2763, _G_H_2774, _D_reached_2764, D, _bucket_2785, _start_2762, _delta_2761, __D_frontier_2763_prev_2799, __G_H_2774_T_2852, __G_H_2774_stored_2853, __G_L_2771_T_2842, __G_L_2771_stored_2843, _G_L_2771, __D_reached_2764_new_2813, __D_reached_2764_merged_2814, _remaining_2786, _condition_2791, finch_size(_active_result_2815, 0), finch_size(_active_result_2815, 1), finch_size(_D_frontier_2763, 1), finch_size(D, 0), finch_size(D, 1), finch_size(__D_reached_2764_merged_2814, 0), finch_size(__D_reached_2764_merged_2814, 1))
                    __D_reached_2764_new_2813 = glam_release!(__D_reached_2764_new_2813, glam_args)
                    _D_frontier_2763 = glam_release!(_D_frontier_2763, glam_args)
                    _active_result_2815 = glam_release!(_active_result_2815, glam_args)
                    _remaining_2786 = glam_release!(_remaining_2786, glam_args)
                end
                _condition_2791 = glam_release!(_condition_2791, glam_args)
                break
            end
            _condition_2791 = glam_release!(_condition_2791, glam_args)
            _G_H_2774 = glam_release!(_G_H_2774, glam_args)
            _G_L_2771 = glam_release!(_G_L_2771, glam_args)
            _bucket_2785 = glam_release!(_bucket_2785, glam_args)
            _delta_2761 = glam_release!(_delta_2761, glam_args)
            _start_2762 = glam_release!(_start_2762, glam_args)
        end
    else
        _condition_2794 = glam_release!(_condition_2794, glam_args)
        _init_arg_2863 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_2864 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        (_init_arg_2863, _init_arg_2864, D, G, ) = kernel_f807edcc58604662b21deebf01e7bd33(D, G, _init_arg_2863, _init_arg_2864)
        _init_arg_2863 = glam_release!(_init_arg_2863, glam_args)
        _init_arg_2864 = glam_release!(_init_arg_2864, glam_args)
        _changed_2861 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_2861, D, G, ) = kernel_4bdff94681944f81bb5b4e886efcc456(D, G, _changed_2861)
        while _changed_2861[]
            _changed_2861 = glam_release!(_changed_2861, glam_args)
            _D_prev_2801 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_2859 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _init_arg_2860 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            (_D_prev_2801, _init_arg_2859, _init_arg_2860, D, D_new, G, ) = kernel_1fb1c3b7d0a640eaa1cfe208d40a2b5e(D, G, _D_prev_2801, D_new, _init_arg_2859, _init_arg_2860, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _init_arg_2859 = glam_release!(_init_arg_2859, glam_args)
            _init_arg_2860 = glam_release!(_init_arg_2860, glam_args)
            _changed_2857 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_prev_2801, _changed_2857, D, D_new, G, ) = kernel_01912655a6a843cb80245c1d5fa729a3(_D_prev_2801, D, D_new, G, _changed_2857)
            while _changed_2857[]
                _changed_2857 = glam_release!(_changed_2857, glam_args)
                _D_prev_2858 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _active_2802 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _D_new_new_2823 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _D_new_merged_2824 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_2857 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                glam_release!(D_new, glam_args)
                (_D_prev_2801, _changed_2857, D, D_new, G, ) = kernel_8827d5c0fa2a4335b2bcf266a48dc425(D, _D_prev_2801, G, D_new, _D_prev_2858, _active_2802, _D_new_new_2823, _D_new_merged_2824, _changed_2857, finch_size(D, 0), finch_size(D, 1), finch_size(_D_prev_2801, 0), finch_size(_D_prev_2801, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_active_2802, 0), finch_size(_active_2802, 1), finch_size(_D_new_merged_2824, 0), finch_size(_D_new_merged_2824, 1))
                _D_new_new_2823 = glam_release!(_D_new_new_2823, glam_args)
                _D_prev_2858 = glam_release!(_D_prev_2858, glam_args)
                _active_2802 = glam_release!(_active_2802, glam_args)
            end
            _changed_2857 = glam_release!(_changed_2857, glam_args)
            break
        end
        _changed_2861 = glam_release!(_changed_2861, glam_args)
    end
    return (D, )
end

function glam_call(matrices, transposes, args...)
    empty!(GLAM_TRANSPOSES)
    for (A, A_T) in zip(matrices, transposes)
        GLAM_TRANSPOSES[A] = A_T
        GLAM_TRANSPOSES[A_T] = A
    end
    results = multi_source_sssp(args...)
    empty!(GLAM_TRANSPOSES)
    return results
end

end
