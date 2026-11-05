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

# The transposes the caller provided for this call, keyed by the tensor they
# transpose and then by the perm of its axes, and the provided tensors.
# glam_call fills them around the driver.
const GLAM_TRANSPOSES = IdDict{Any, Dict{Any, Any}}()
const GLAM_PROVIDED = Base.IdSet{Any}()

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
    empty!(GLAM_PROVIDED)
    return nothing
end

# Release tns unless it is one of the arguments the driver was called with,
# or a transpose the caller provided. The driver binds the result, nothing, to
# the released alias, so releasing it again does nothing.
function glam_release!(tns, args::Tuple)
    any(arg -> arg === tns, args) && return nothing
    tns in GLAM_PROVIDED || glam_release!(tns)
    return nothing
end

glam_release!(::Nothing, ::Tuple) = nothing

# Transposes the caller provided, which the GLAM backend looks up outside of
# Finch kernels. A transpose which was not provided is computed by a copy in
# a Finch kernel instead.

# Register the transposes the caller provided for this call: targets[k] is
# sources[k] with its axes permuted by perms[k], 0-based axes as in GLAM.
function glam_register_transposes!(sources, perms, targets)
    for (A, perm, P) in zip(sources, perms, targets)
        get!(Dict{Any, Any}, GLAM_TRANSPOSES, A)[Tuple(perm)] = P
        push!(GLAM_PROVIDED, P)
    end
    return nothing
end

# Whether the caller provided A with its axes permuted by perm, as a Bool
# scalar.
function glam_has_transpose(A, perm)
    found = haskey(get(GLAM_TRANSPOSES, A, Dict{Any, Any}()), perm)
    return Finch.Tensor(Finch.ElementLevel(false, Bool[found]))
end

# The transpose of A by perm the caller provided.
glam_transpose(A, perm) = GLAM_TRANSPOSES[A][perm]

# Dimension sizes the GLAM backend computes outside of Finch kernels.

# The positions level `level` of A stores per position of the level above
# it, 0-based and the innermost level by default, as a Float64 scalar with
# fill 0.0. This reads only the shape or ptr vector of the level.
function glam_dimension_size(A, level = ndims(A) - 1)
    lvl = A.lvl
    for _ in 1:level
        lvl = lvl.lvl
    end
    return Finch.Tensor(Finch.ElementLevel(0.0, Float64[glam_child_positions(lvl)]))
end

# The positions lvl stores per position of the level above it.
glam_child_positions(lvl::Finch.DenseLevel) = lvl.shape

function glam_child_positions(
    lvl::Union{Finch.SparseListLevel, Finch.SparseByteMapLevel, Finch.SparseHashLevel},
)
    ptr = lvl.ptr
    return (ptr[end] - ptr[1]) / (length(ptr) - 1)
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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#25715 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#25715, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = 1
        v5 = 1
    Finch.@finch_kernel function kernel_b595319389ff49349c8b82d2883d7433(v0,v1,v2,v3,v4,v5)
        v2 .= Inf
        for v10 = 1:v4
            for v11 = 1:v5
                v2[v11,v10] <<Finch.initwrite(Inf)>>= ifelse(v0[v11,v10],0.0,Inf)
            end
        end
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= true
        return v3,v2,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#25684 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#25686 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#25687 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#25684, #init_arg#25686, #init_arg#25687, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_a037e3e1c89142cab7da1717b64288a4(v0,v1,v2,v3,v4,v5,v6)
        v2 .= Inf
        for v11 = 1:v5
            for v12 = 1:v6
                v2[v12,v11] <<Finch.initwrite(Inf)>>= v0[v12,v11]
            end
        end
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v3,v4,v0,v1
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#25685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#25684 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#25689 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#25690 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#25684, #init_arg#25689, #init_arg#25690, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = 1
        v8 = 1
        v10 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_8ef59bd34f904dccb55527892bc69795(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v15,v16)
        v4 .= Inf
        for v17 = 1:v7
            for v18 = 1:v8
                if !isequal(v0[v18,v17],Inf)
                    for v19 = 1:v10
                        v4[v19,v17] <<min>>= (v0[v18,v17] + v1[v19,v18])
                    end
                end
            end
        end
        for v20 = 1:v15
            for v21 = 1:v16
                v0[v21,v20] <<min>>= v4[v21,v20]
            end
        end
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v2,1)
        return v3,v5,v6,v0,v1
    end
end)

# block kernel 3
# arguments: ##active#25685_alt#25688 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#25684 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_in_dense#25691 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#25706 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#25685_alt#25688, ##active#25685_in_dense#25691, #D_prev#25684, #changed#25706, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_db2ef5105bb44823a93caa1f1360c837(v0,v1,v2,v3,v4,v5)
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= true
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= true
        return v0,v4,v1,v5,v2,v3
    end
end)

# block kernel 4
# arguments: #D_prev#25684 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_alt#25688 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_in_dense#25691 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#25685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#25697 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#25685_alt#25688, ##active#25685_in_dense#25691, #D_prev#25684, #active#25685, #changed#25697, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
        v13 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_d09f25c22dfa474e8e18751a48bdf4c1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v13,v16,v17,v18,v19)
        v5 .= Inf
        for v20 = 1:v8
            for v21 = 1:v9
                v5[v21,v20] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21,v20],v1[v21,v20]),v1[v21,v20],Inf)
            end
        end
        for v22 = 1:v16
            for v23 = 1:v17
                if !isequal(v5[v23,v22],Inf)
                    v0[v23,v22] := v1[v23,v22]
                end
            end
        end
        v6 .= Inf
        for v24 = 1:v16
            for v25 = 1:v17
                if !isequal(v5[v25,v24],Inf)
                    for v26 = 1:v13
                        v6[v26,v24] <<min>>= (v5[v25,v24] + v2[v26,v25])
                    end
                end
            end
        end
        for v27 = 1:v18
            for v28 = 1:v19
                v1[v28,v27] <<min>>= v6[v28,v27]
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= true
        return v3,v4,v0,v5,v7,v1,v2
    end
end)

# block kernel 5
# arguments: #D_prev#25684 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_alt#25688 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_in_dense#25691 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#25685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#25684_prev#25698 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#25684_prev#25698, ##active#25685_alt#25688, ##active#25685_in_dense#25691, #D_prev#25684, #active#25685, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_b0619eaab1aa414e86e8e92f4d0edaba(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                v6[v20,v19] <<Finch.initwrite(Inf)>>= v0[v20,v19]
            end
        end
        return v6,v1,v2,v0,v3,v4,v5
    end
end)

# block kernel 6
# arguments: #D_prev#25684 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#25684_prev#25698 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_alt#25688 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#25685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_nnz#25694 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#25685_use_dense#25692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#25685_to_sparse#25693 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#25684_prev#25698, ##active#25685_alt#25688, ##active#25685_to_sparse#25693, ##active#25685_use_dense#25692, #D_prev#25684, #active#25685, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_0fa16b7bce10424c9312612b018c8f70(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v19,v20)
        v5 .= Inf
        for v21 = 1:v9
            for v22 = 1:v10
                v5[v22,v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v22,v21],v1[v22,v21]),v1[v22,v21],Inf)
            end
        end
        v6 .= 0
        for v23 = 1:v19
            for v24 = 1:v20
                v6[] += !isequal(v5[v24,v23],Inf)
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > (0.1 * (finch_size(v5,0) * finch_size(v5,1))))
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v7[])
        return v2,v3,v8,v7,v0,v5,v1,v4
    end
end)

# block kernel 7
# arguments: #active#25685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#25684_prev#25698 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_use_dense#25692 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#25684 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_alt#25688 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#25684_prev#25698, ##active#25685_alt#25688, ##active#25685_use_dense#25692, #D_prev#25684, #active#25685, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_5fc8bcb360e74b58a6cf1e69af4abb4d(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                if !isequal(v0[v20,v19],Inf)
                    v6[v20,v19] <<Finch.initwrite(Inf)>>= v0[v20,v19]
                end
            end
        end
        return v1,v6,v2,v3,v0,v4,v5
    end
end)

# block kernel 8
# arguments: #D_prev#25684 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#25684_prev#25698 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#25685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_alt#25688 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#25684_prev#25698, ##active#25685_alt#25688, #D_prev#25684, #active#25685, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_1bb589e48cd84e3eac1cc9a6afcad60e(v0,v1,v2,v3,v4,v5,v6,v7)
        v5 .= Inf
        for v18 = 1:v6
            for v19 = 1:v7
                if !isequal(ifelse(!isequal(v0[v19,v18],v1[v19,v18]),v1[v19,v18],Inf),Inf)
                    v5[v19,v18] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v19,v18],v1[v19,v18]),v1[v19,v18],Inf)
                end
            end
        end
        return v2,v5,v0,v3,v1,v4
    end
end)

# block kernel 9
# arguments: ##active#25685_stored#25695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25685_alt#25688 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#25684_prev#25698 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#25684 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#25685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_use_dense#25692 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#25684_prev#25698, ##active#25685_alt#25688, ##active#25685_use_dense#25692, #D_prev#25684, #active#25685, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b6b4f91daa7b479ba4ebcc88676f4cf5(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v7,v3,v4,v5,v6
    end
end)

# block kernel 10
# arguments: ##active#25685_alt#25688 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#25684_prev#25698 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_use_dense#25692 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#25684 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#25685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#25684_prev#25698, ##active#25685_alt#25688, ##active#25685_use_dense#25692, #D_prev#25684, #active#25685, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_f63e5104a4a74e42a2bc4543e9be4458(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                v6[v20,v19] <<Finch.initwrite(Inf)>>= v0[v20,v19]
            end
        end
        return v1,v0,v2,v3,v6,v4,v5
    end
end)

# block kernel 11
# arguments: ##active#25685_use_dense#25692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#25684_prev#25698 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_alt#25688 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#25684 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#25685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_in_dense#25691 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#25684_prev#25698, ##active#25685_alt#25688, ##active#25685_in_dense#25691, ##active#25685_use_dense#25692, #D_prev#25684, #active#25685, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_87bcebc549fa4b0ba88f8c85ae1e66e7(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v7,v0,v3,v4,v5,v6
    end
end)

# block kernel 12
# arguments: #active#25685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#25684 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#25684_prev#25698 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_alt#25688 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_in_dense#25691 :: FiberTensorFType(ElementLevelFType(fv=False)), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#25684_prev#25698, ##active#25685_alt#25688, ##active#25685_in_dense#25691, #D_prev#25684, #active#25685, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = 1
        v9 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_47542391ea3a44a6806b2a459cf80939(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
        for v22 = 1:v8
            for v23 = 1:v9
                if !isequal(v0[v23,v22],Inf)
                    v2[v23,v22] := v1[v23,v22]
                end
            end
        end
        v7 .= Inf
        for v24 = 1:v8
            for v25 = 1:v9
                if !isequal(v0[v25,v24],Inf)
                    for v26 = 1:v15
                        v7[v26,v24] <<min>>= (v0[v25,v24] + v3[v26,v25])
                    end
                end
            end
        end
        return v4,v5,v6,v2,v0,v1,v7,v3
    end
end)

# block kernel 13
# arguments: ##active#25685_alt#25688 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#25684 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#25684_prev#25698 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_in_dense#25691 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#25685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#25684_prev#25698, ##active#25685_alt#25688, ##active#25685_in_dense#25691, #D_prev#25684, #active#25685, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = 1
        v9 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_d0915070eae540afb9f81b6f98a30a8d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
        for v22 = 1:v8
            for v23 = 1:v9
                if !isequal(v0[v23,v22],Inf)
                    v2[v23,v22] := v1[v23,v22]
                end
            end
        end
        v7 .= Inf
        for v24 = 1:v8
            for v25 = 1:v9
                if !isequal(v0[v25,v24],Inf)
                    for v26 = 1:v15
                        v7[v26,v24] <<min>>= (v0[v25,v24] + v3[v26,v25])
                    end
                end
            end
        end
        return v4,v0,v5,v2,v6,v1,v7,v3
    end
end)

# block kernel 14
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#25684 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#25684_prev#25698 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_alt#25688 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_in_dense#25691 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#25685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#25684_changed#25701 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#25705 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#25697 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#25685_alt#25688, ##active#25685_in_dense#25691, #D_prev#25684, #active#25685, #changed#25697, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v13 = 1
        v14 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_7ee8b464c35943338e813eac208f5919(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v25 = 1:v13
            for v26 = 1:v14
                v0[v26,v25] <<min>>= v1[v26,v25]
            end
        end
        v8 .= false
        for v27 = 1:v15
            for v28 = 1:v16
                v8[] |= !isequal(v2[v28,v27],v3[v28,v27])
            end
        end
        v9 .= false
        for v29 = 1:v11
            for v30 = 1:v12
                v9[] |= !isequal(v0[v30,v29],v2[v30,v29])
            end
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= Finch.or(v8[],v9[])
        return v4,v5,v2,v6,v10,v0,v7
    end
end)

# block kernel 15
# arguments: ##active#25685_in_dense#25691 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#25685_in_alt#25696 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#25685_in_alt#25696, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_51ebdf984f7d433d8683630f2425588a(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1, 1)))

function multi_source_sssp(G, S)
    local D, _changed_25715, _D_prev_25684, _init_arg_25686, _init_arg_25687, _active_25685, D_new, _init_arg_25689, _init_arg_25690, __active_25685_alt_25688, __active_25685_in_dense_25691, _changed_25706, _changed_25697, __D_prev_25684_prev_25698, __active_25685_nnz_25694, __active_25685_use_dense_25692, __active_25685_to_sparse_25693, __active_25685_stored_25695, __D_prev_25684_changed_25701, _D_changed_25705, __active_25685_in_alt_25696
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _changed_25715 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_25715, D, G, ) = kernel_b595319389ff49349c8b82d2883d7433(S, G, D, _changed_25715, finch_size(S, 0), finch_size(S, 1))
    while _changed_25715[]
        _changed_25715 = glam_release!(_changed_25715, glam_args)
        _D_prev_25684 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _init_arg_25686 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_25687 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_prev_25684, _init_arg_25686, _init_arg_25687, D, G, ) = kernel_a037e3e1c89142cab7da1717b64288a4(D, G, _D_prev_25684, _init_arg_25686, _init_arg_25687, finch_size(D, 0), finch_size(D, 1))
        _active_25685 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_25686[]) * Int(_init_arg_25687[]))), Int(_init_arg_25687[])), Int(_init_arg_25686[])))
        _init_arg_25686 = glam_release!(_init_arg_25686, glam_args)
        _init_arg_25687 = glam_release!(_init_arg_25687, glam_args)
        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _init_arg_25689 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_25690 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_prev_25684, _init_arg_25689, _init_arg_25690, D, G, ) = kernel_8ef59bd34f904dccb55527892bc69795(D, G, _active_25685, _D_prev_25684, D_new, _init_arg_25689, _init_arg_25690, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
        _active_25685 = glam_release!(_active_25685, glam_args)
        D_new = glam_release!(D_new, glam_args)
        __active_25685_alt_25688 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_25689[]) * Int(_init_arg_25690[]))), Int(_init_arg_25690[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_25689[]) + 1)), zeros(Bool, Int(_init_arg_25689[]) * Int(_init_arg_25690[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_25689[])))
        _init_arg_25689 = glam_release!(_init_arg_25689, glam_args)
        _init_arg_25690 = glam_release!(_init_arg_25690, glam_args)
        __active_25685_in_dense_25691 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _changed_25706 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_25685_alt_25688, __active_25685_in_dense_25691, _D_prev_25684, _changed_25706, D, G, ) = kernel_db2ef5105bb44823a93caa1f1360c837(__active_25685_alt_25688, _D_prev_25684, D, G, __active_25685_in_dense_25691, _changed_25706)
        while _changed_25706[]
            _changed_25706 = glam_release!(_changed_25706, glam_args)
            _active_25685 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_25684, 0), finch_size(_D_prev_25684, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_25684, 0), finch_size(_D_prev_25684, 1), ))
            _changed_25697 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_25685_alt_25688, __active_25685_in_dense_25691, _D_prev_25684, _active_25685, _changed_25697, D, G, ) = kernel_d09f25c22dfa474e8e18751a48bdf4c1(_D_prev_25684, D, G, __active_25685_alt_25688, __active_25685_in_dense_25691, _active_25685, D_new, _changed_25697, finch_size(_D_prev_25684, 0), finch_size(_D_prev_25684, 1), finch_size(G, 1), finch_size(_active_25685, 0), finch_size(_active_25685, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            D_new = glam_release!(D_new, glam_args)
            while _changed_25697[]
                _changed_25697 = glam_release!(_changed_25697, glam_args)
                __D_prev_25684_prev_25698 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_25684, 0), finch_size(_D_prev_25684, 1), ))
                (__D_prev_25684_prev_25698, __active_25685_alt_25688, __active_25685_in_dense_25691, _D_prev_25684, _active_25685, D, G, ) = kernel_b0619eaab1aa414e86e8e92f4d0edaba(_D_prev_25684, __active_25685_alt_25688, __active_25685_in_dense_25691, _active_25685, D, G, __D_prev_25684_prev_25698, finch_size(_D_prev_25684, 0), finch_size(_D_prev_25684, 1))
                if __active_25685_in_dense_25691[]
                    __active_25685_in_dense_25691 = glam_release!(__active_25685_in_dense_25691, glam_args)
                    _active_25685 = glam_release!(_active_25685, glam_args)
                    _active_25685 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_25684, 0), finch_size(_D_prev_25684, 1), ))
                    __active_25685_nnz_25694 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_25685_use_dense_25692 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_25685_to_sparse_25693 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_25684_prev_25698, __active_25685_alt_25688, __active_25685_to_sparse_25693, __active_25685_use_dense_25692, _D_prev_25684, _active_25685, D, G, ) = kernel_0fa16b7bce10424c9312612b018c8f70(_D_prev_25684, D, __D_prev_25684_prev_25698, __active_25685_alt_25688, G, _active_25685, __active_25685_nnz_25694, __active_25685_use_dense_25692, __active_25685_to_sparse_25693, finch_size(_D_prev_25684, 0), finch_size(_D_prev_25684, 1), finch_size(_active_25685, 0), finch_size(_active_25685, 1))
                    __active_25685_nnz_25694 = glam_release!(__active_25685_nnz_25694, glam_args)
                    if __active_25685_to_sparse_25693[]
                        __active_25685_to_sparse_25693 = glam_release!(__active_25685_to_sparse_25693, glam_args)
                        __active_25685_alt_25688 = glam_release!(__active_25685_alt_25688, glam_args)
                        __active_25685_alt_25688 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_active_25685, 0), finch_size(_active_25685, 1), ))
                        (__D_prev_25684_prev_25698, __active_25685_alt_25688, __active_25685_use_dense_25692, _D_prev_25684, _active_25685, D, G, ) = kernel_5fc8bcb360e74b58a6cf1e69af4abb4d(_active_25685, __D_prev_25684_prev_25698, __active_25685_use_dense_25692, _D_prev_25684, D, G, __active_25685_alt_25688, finch_size(_active_25685, 0), finch_size(_active_25685, 1))
                    else
                        __active_25685_to_sparse_25693 = glam_release!(__active_25685_to_sparse_25693, glam_args)
                    end
                else
                    __active_25685_in_dense_25691 = glam_release!(__active_25685_in_dense_25691, glam_args)
                    __active_25685_alt_25688 = glam_release!(__active_25685_alt_25688, glam_args)
                    __active_25685_alt_25688 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_D_prev_25684, 0), finch_size(_D_prev_25684, 1), ))
                    (__D_prev_25684_prev_25698, __active_25685_alt_25688, _D_prev_25684, _active_25685, D, G, ) = kernel_1bb589e48cd84e3eac1cc9a6afcad60e(_D_prev_25684, D, __D_prev_25684_prev_25698, _active_25685, G, __active_25685_alt_25688, finch_size(_D_prev_25684, 0), finch_size(_D_prev_25684, 1))
                    __active_25685_stored_25695 = glam_dimension_size(__active_25685_alt_25688, 1)
                    __active_25685_use_dense_25692 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_25684_prev_25698, __active_25685_alt_25688, __active_25685_use_dense_25692, _D_prev_25684, _active_25685, D, G, ) = kernel_b6b4f91daa7b479ba4ebcc88676f4cf5(__active_25685_stored_25695, __active_25685_alt_25688, __D_prev_25684_prev_25698, _D_prev_25684, _active_25685, D, G, __active_25685_use_dense_25692)
                    __active_25685_stored_25695 = glam_release!(__active_25685_stored_25695, glam_args)
                    if __active_25685_use_dense_25692[]
                        _active_25685 = glam_release!(_active_25685, glam_args)
                        _active_25685 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_25685_alt_25688, 0), finch_size(__active_25685_alt_25688, 1), ))
                        (__D_prev_25684_prev_25698, __active_25685_alt_25688, __active_25685_use_dense_25692, _D_prev_25684, _active_25685, D, G, ) = kernel_f63e5104a4a74e42a2bc4543e9be4458(__active_25685_alt_25688, __D_prev_25684_prev_25698, __active_25685_use_dense_25692, _D_prev_25684, D, G, _active_25685, finch_size(__active_25685_alt_25688, 0), finch_size(__active_25685_alt_25688, 1))
                    end
                end
                __active_25685_in_dense_25691 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_prev_25684_prev_25698, __active_25685_alt_25688, __active_25685_in_dense_25691, __active_25685_use_dense_25692, _D_prev_25684, _active_25685, D, G, ) = kernel_87bcebc549fa4b0ba88f8c85ae1e66e7(__active_25685_use_dense_25692, __D_prev_25684_prev_25698, __active_25685_alt_25688, _D_prev_25684, _active_25685, D, G, __active_25685_in_dense_25691)
                if __active_25685_use_dense_25692[]
                    __active_25685_use_dense_25692 = glam_release!(__active_25685_use_dense_25692, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_25685, 0), finch_size(G, 1), ))
                    (__D_prev_25684_prev_25698, __active_25685_alt_25688, __active_25685_in_dense_25691, _D_prev_25684, _active_25685, D, D_new, G, ) = kernel_47542391ea3a44a6806b2a459cf80939(_active_25685, D, _D_prev_25684, G, __D_prev_25684_prev_25698, __active_25685_alt_25688, __active_25685_in_dense_25691, D_new, finch_size(_active_25685, 0), finch_size(_active_25685, 1), finch_size(G, 1))
                else
                    __active_25685_use_dense_25692 = glam_release!(__active_25685_use_dense_25692, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_25685_alt_25688, 0), finch_size(G, 1), ))
                    (__D_prev_25684_prev_25698, __active_25685_alt_25688, __active_25685_in_dense_25691, _D_prev_25684, _active_25685, D, D_new, G, ) = kernel_d0915070eae540afb9f81b6f98a30a8d(__active_25685_alt_25688, D, _D_prev_25684, G, __D_prev_25684_prev_25698, __active_25685_in_dense_25691, _active_25685, D_new, finch_size(__active_25685_alt_25688, 0), finch_size(__active_25685_alt_25688, 1), finch_size(G, 1))
                end
                __D_prev_25684_changed_25701 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _D_changed_25705 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _changed_25697 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_25685_alt_25688, __active_25685_in_dense_25691, _D_prev_25684, _active_25685, _changed_25697, D, G, ) = kernel_7ee8b464c35943338e813eac208f5919(D, D_new, _D_prev_25684, __D_prev_25684_prev_25698, __active_25685_alt_25688, __active_25685_in_dense_25691, _active_25685, G, __D_prev_25684_changed_25701, _D_changed_25705, _changed_25697, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_D_prev_25684, 0), finch_size(_D_prev_25684, 1))
                __D_prev_25684_changed_25701 = glam_release!(__D_prev_25684_changed_25701, glam_args)
                __D_prev_25684_prev_25698 = glam_release!(__D_prev_25684_prev_25698, glam_args)
                _D_changed_25705 = glam_release!(_D_changed_25705, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_25697 = glam_release!(_changed_25697, glam_args)
            break
        end
        _changed_25706 = glam_release!(_changed_25706, glam_args)
        __active_25685_in_alt_25696 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_25685_in_alt_25696, D, ) = kernel_51ebdf984f7d433d8683630f2425588a(__active_25685_in_dense_25691, D, __active_25685_in_alt_25696)
        __active_25685_alt_25688 = glam_release!(__active_25685_alt_25688, glam_args)
        __active_25685_in_dense_25691 = glam_release!(__active_25685_in_dense_25691, glam_args)
        _D_prev_25684 = glam_release!(_D_prev_25684, glam_args)
        _active_25685 = glam_release!(_active_25685, glam_args)
        if __active_25685_in_alt_25696[]
            __active_25685_in_alt_25696 = glam_release!(__active_25685_in_alt_25696, glam_args)
        else
            __active_25685_in_alt_25696 = glam_release!(__active_25685_in_alt_25696, glam_args)
        end
        break
    end
    _changed_25715 = glam_release!(_changed_25715, glam_args)
    return (D, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = multi_source_sssp(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
