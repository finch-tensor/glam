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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#26662 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#26662, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = 1
        v5 = 1
    Finch.@finch_kernel function kernel_10874dcb0a2b487e8511e33d0539c19b(v0,v1,v2,v3,v4,v5)
        v2 .= Inf
        for v10 = 1:v4
            for v11 = 1:v5
                v2[v11,v10] <<Finch.initwrite(Inf)>>= ifelse(v0[v11,v10],0.0,Inf)
            end
        end
        v3[] <<Finch.initwrite(false)>>= true
        return v3,v2,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#26620 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#26621 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#26618, #init_arg#26620, #init_arg#26621, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_73a921e721c64a23b37c91880892a592(v0,v1,v2,v3,v4,v5,v6)
        v2 .= Inf
        for v11 = 1:v5
            for v12 = 1:v6
                v2[v12,v11] <<Finch.initwrite(Inf)>>= v0[v12,v11]
            end
        end
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v3,v4,v0,v1
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26619 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#26623 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#26624 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#26618, #init_arg#26623, #init_arg#26624, D, G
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
    Finch.@finch_kernel function kernel_e6e59b5fc6b645c6b1259e39c3efa671(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v15,v16)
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
        v5[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v6[] <<Finch.initwrite(0)>>= finch_size(v2,1)
        return v3,v5,v6,v0,v1
    end
end)

# block kernel 3
# arguments: ##active#26619_alt#26622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26619_in_dense#26625 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#26653 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26619_alt#26622, ##active#26619_in_dense#26625, #D_prev#26618, #changed#26653, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e81d35c8e1894c689d7fa9424388b8ea(v0,v1,v2,v3,v4,v5)
        v4[] <<Finch.initwrite(false)>>= true
        v5[] <<Finch.initwrite(false)>>= true
        return v0,v4,v1,v5,v2,v3
    end
end)

# block kernel 4
# arguments: #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26619_alt#26622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26619_in_dense#26625 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#26619 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#26619_alt#26622, ##active#26619_in_dense#26625, #D_prev#26618, #active#26619, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
        v12 = 1
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_30c0063e764448248f1d76803978a1e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12,v15,v16,v17,v18)
        v5 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                v5[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v20,v19],v1[v20,v19]),v1[v20,v19],Inf)
            end
        end
        for v21 = 1:v15
            for v22 = 1:v16
                if !isequal(v5[v22,v21],Inf)
                    v0[v22,v21] := v1[v22,v21]
                end
            end
        end
        v6 .= Inf
        for v23 = 1:v15
            for v24 = 1:v16
                if !isequal(v5[v24,v23],Inf)
                    for v25 = 1:v12
                        v6[v25,v23] <<min>>= (v5[v24,v23] + v2[v25,v24])
                    end
                end
            end
        end
        for v26 = 1:v17
            for v27 = 1:v18
                v1[v27,v26] <<min>>= v6[v27,v26]
            end
        end
        return v3,v4,v0,v5,v1,v2
    end
end)

# block kernel 5
# arguments: ##G_T#26631_stored#26632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26637_stored#26639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26619_alt#26622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26619_in_dense#26625 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#26631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#26633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#26619 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#26644 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26631_stored#26632, ##G_T#26637_stored#26639, ##active#26619_alt#26622, ##active#26619_in_dense#26625, #D_prev#26618, #G_T#26631, #G_stored#26633, #active#26619, #changed#26644, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_412b00187eca44899903e2654fb222df(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 6
# arguments: #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#26631_stored#26632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26637_stored#26639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26619_alt#26622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26619_in_dense#26625 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#26633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#26619 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26618_prev#26645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#26618_prev#26645, ##G_T#26631_stored#26632, ##G_T#26637_stored#26639, ##active#26619_alt#26622, ##active#26619_in_dense#26625, #D_prev#26618, #G_T#26631, #G_stored#26633, #active#26619, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_1dc279d0057f49e4b638b4632266caa6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                v10[v26,v25] <<Finch.initwrite(Inf)>>= v0[v26,v25]
            end
        end
        return v10,v1,v2,v3,v4,v0,v5,v6,v7,v8,v9
    end
end)

# block kernel 7
# arguments: #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26618_prev#26645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#26631_stored#26632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26637_stored#26639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26619_alt#26622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#26631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#26633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26619 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26619_nnz#26628 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#26619_use_dense#26626 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26619_to_sparse#26627 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#26618_prev#26645, ##G_T#26631_stored#26632, ##G_T#26637_stored#26639, ##active#26619_alt#26622, ##active#26619_to_sparse#26627, ##active#26619_use_dense#26626, #D_prev#26618, #G_T#26631, #G_stored#26633, #active#26619, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_eb8582b2cf06408e8f09022615f1a3d3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v25,v26)
        v9 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                v9[v28,v27] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v28,v27],v1[v28,v27]),v1[v28,v27],Inf)
            end
        end
        v10 .= 0
        for v29 = 1:v25
            for v30 = 1:v26
                v10[] += !isequal(v9[v30,v29],Inf)
            end
        end
        v11[] <<Finch.initwrite(false)>>= (v10[] > (0.1 * (finch_size(v9,0) * finch_size(v9,1))))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v3,v4,v5,v12,v11,v0,v6,v7,v9,v1,v8
    end
end)

# block kernel 8
# arguments: #active#26619 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26618_prev#26645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#26631_stored#26632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26637_stored#26639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26619_use_dense#26626 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#26631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#26633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26619_alt#26622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#26618_prev#26645, ##G_T#26631_stored#26632, ##G_T#26637_stored#26639, ##active#26619_alt#26622, ##active#26619_use_dense#26626, #D_prev#26618, #G_T#26631, #G_stored#26633, #active#26619, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_89d0b20a09c249879fe7ca9f99f7ae39(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                if !isequal(v0[v26,v25],Inf)
                    v10[v26,v25] <<Finch.initwrite(Inf)>>= v0[v26,v25]
                end
            end
        end
        return v1,v2,v3,v10,v4,v5,v6,v7,v0,v8,v9
    end
end)

# block kernel 9
# arguments: #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26618_prev#26645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#26631_stored#26632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26637_stored#26639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#26633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#26619 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26619_alt#26622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#26618_prev#26645, ##G_T#26631_stored#26632, ##G_T#26637_stored#26639, ##active#26619_alt#26622, #D_prev#26618, #G_T#26631, #G_stored#26633, #active#26619, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_cf67d815815747a79495aa3971689bae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                if !isequal(ifelse(!isequal(v0[v25,v24],v1[v25,v24]),v1[v25,v24],Inf),Inf)
                    v9[v25,v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v25,v24],v1[v25,v24]),v1[v25,v24],Inf)
                end
            end
        end
        return v2,v3,v4,v9,v0,v5,v6,v7,v1,v8
    end
end)

# block kernel 10
# arguments: ##active#26619_stored#26629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26619_alt#26622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26618_prev#26645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#26631_stored#26632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26637_stored#26639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#26631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#26633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#26619 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26619_use_dense#26626 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#26618_prev#26645, ##G_T#26631_stored#26632, ##G_T#26637_stored#26639, ##active#26619_alt#26622, ##active#26619_use_dense#26626, #D_prev#26618, #G_T#26631, #G_stored#26633, #active#26619, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e9fd9b0216bb4ab694f8ae16f48ffcbf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v1,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 11
# arguments: ##active#26619_alt#26622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26618_prev#26645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#26631_stored#26632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26637_stored#26639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26619_use_dense#26626 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#26631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#26633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26619 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#26618_prev#26645, ##G_T#26631_stored#26632, ##G_T#26637_stored#26639, ##active#26619_alt#26622, ##active#26619_use_dense#26626, #D_prev#26618, #G_T#26631, #G_stored#26633, #active#26619, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_d35735079af142df982d358fef076dd8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                v10[v26,v25] <<Finch.initwrite(Inf)>>= v0[v26,v25]
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 12
# arguments: ##active#26619_use_dense#26626 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#26618_prev#26645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#26631_stored#26632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26637_stored#26639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26619_alt#26622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#26631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#26633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#26619 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26619_in_dense#26625 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#26618_prev#26645, ##G_T#26631_stored#26632, ##G_T#26637_stored#26639, ##active#26619_alt#26622, ##active#26619_in_dense#26625, ##active#26619_use_dense#26626, #D_prev#26618, #G_T#26631, #G_stored#26633, #active#26619, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e52551f99a8d4d7db26003413240f478(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v11,v0,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 13
# arguments: #active#26619 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#26631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#26631_stored#26632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#26633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#26618_prev#26645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#26637_stored#26639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26619_alt#26622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26619_in_dense#26625 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#26634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#26635 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#26636 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#26618_prev#26645, ##G_T#26631_stored#26632, ##G_T#26637_stored#26639, ##active#26619_alt#26622, ##active#26619_in_dense#26625, #D_prev#26618, #G_T#26631, #G_stored#26633, #active#26619, #push_pull_condition#26636, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_c13522e6924b423d89d5ae3e966739ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                if !isequal(v0[v29,v28],Inf)
                    v2[v29,v28] := v1[v29,v28]
                end
            end
        end
        v11[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v3,0),1)) * max(min(finch_size(v0,1),v4[]),1))
        v12[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(finch_size(v0,1),finch_size(v5,0)),1)) * max(v6[],1))
        v13[] <<Finch.initwrite(false)>>= (v11[] <= v12[])
        return v7,v4,v8,v9,v10,v2,v3,v6,v0,v13,v1,v5
    end
end)

# block kernel 14
# arguments: #active#26619 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#26631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26618_prev#26645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#26631_stored#26632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26637_stored#26639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26619_alt#26622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26619_in_dense#26625 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#26633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#27230 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#26618_prev#26645, ##G_T#26631_stored#26632, ##G_T#26637_stored#26639, ##active#26619_alt#26622, ##active#26619_in_dense#26625, #D_prev#26618, #G_T#26631, #G_stored#26633, #active#26619, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_ae450b7a74164bb183ed71a652e347aa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= Inf
        for v29 = 1:v13
            for v30 = 1:v15
                v12 .= Inf
                for v31 = 1:v14
                    v12[] <<min>>= (v0[v31,v29] + v1[v31,v30])
                end
                v11[v30,v29] <<min>>= v12[]
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v8,v0,v9,v11,v10
    end
end)

# block kernel 15
# arguments: #active#26619 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26618_prev#26645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#26631_stored#26632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26637_stored#26639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26619_alt#26622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26619_in_dense#26625 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#26631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#26633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#26618_prev#26645, ##G_T#26631_stored#26632, ##G_T#26637_stored#26639, ##active#26619_alt#26622, ##active#26619_in_dense#26625, #D_prev#26618, #G_T#26631, #G_stored#26633, #active#26619, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = 1
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_033f0b6750cc47f9a91ebf74a5b65371(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v11 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                if !isequal(v0[v29,v28],Inf)
                    for v30 = 1:v15
                        v11[v30,v28] <<min>>= (v0[v29,v28] + v1[v30,v29])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v1
    end
end)

# block kernel 16
# arguments: ##active#26619_alt#26622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26618_prev#26645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#26631_stored#26632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26637_stored#26639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26619_in_dense#26625 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#26633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#26619 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#26618_prev#26645, ##G_T#26631_stored#26632, ##G_T#26637_stored#26639, ##active#26619_alt#26622, ##active#26619_in_dense#26625, #D_prev#26618, #G_T#26631, #G_stored#26633, #active#26619, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_e5c29035e75a48fb970db345fbe44a00(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        for v25 = 1:v11
            for v26 = 1:v12
                if !isequal(v0[v26,v25],Inf)
                    v2[v26,v25] := v1[v26,v25]
                end
            end
        end
        return v3,v4,v5,v0,v6,v2,v7,v8,v9,v1,v10
    end
end)

# block kernel 17
# arguments: ##active#26619_alt#26622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#26631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#26619_alt#26622_stored#26638 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26637_stored#26639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#26633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#26618_prev#26645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#26631_stored#26632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26619_in_dense#26625 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26619 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#26641 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#26642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#26643 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#26618_prev#26645, ##G_T#26631_stored#26632, ##G_T#26637_stored#26639, ##active#26619_alt#26622, ##active#26619_in_dense#26625, #D_prev#26618, #G_T#26631, #G_stored#26633, #active#26619, #push_pull_condition#26643, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1143bb3f9d184cb496278ec4ee011f28(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v13[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v6,v7,v3,v0,v8,v9,v1,v5,v10,v14,v11,v4
    end
end)

# block kernel 18
# arguments: ##active#26619_alt#26622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#26631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26618_prev#26645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#26631_stored#26632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26637_stored#26639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26619_in_dense#26625 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#26633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#26619 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#27363 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#26618_prev#26645, ##G_T#26631_stored#26632, ##G_T#26637_stored#26639, ##active#26619_alt#26622, ##active#26619_in_dense#26625, #D_prev#26618, #G_T#26631, #G_stored#26633, #active#26619, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_9e761ca5e2304b1eb9edef0f5a80f900(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= Inf
        for v29 = 1:v13
            for v30 = 1:v15
                v12 .= Inf
                for v31 = 1:v14
                    v12[] <<min>>= (v0[Finch.follow(v31),v29] + v1[v31,v30])
                end
                v11[v30,v29] <<min>>= v12[]
            end
        end
        return v2,v3,v4,v0,v5,v6,v1,v7,v8,v9,v11,v10
    end
end)

# block kernel 19
# arguments: ##active#26619_alt#26622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26618_prev#26645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#26631_stored#26632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26637_stored#26639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26619_in_dense#26625 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#26631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#26633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#26619 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#26618_prev#26645, ##G_T#26631_stored#26632, ##G_T#26637_stored#26639, ##active#26619_alt#26622, ##active#26619_in_dense#26625, #D_prev#26618, #G_T#26631, #G_stored#26633, #active#26619, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = 1
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_8124413a9f33462581d8f415478204d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v11 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                if !isequal(v0[v29,v28],Inf)
                    for v30 = 1:v15
                        v11[v30,v28] <<min>>= (v0[v29,v28] + v1[v30,v29])
                    end
                end
            end
        end
        return v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v1
    end
end)

# block kernel 20
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26618 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26618_prev#26645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#26631_stored#26632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26637_stored#26639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26619_alt#26622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26619_in_dense#26625 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#26633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#26619 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26618_changed#26648 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#26652 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#26644 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26631_stored#26632, ##G_T#26637_stored#26639, ##active#26619_alt#26622, ##active#26619_in_dense#26625, #D_prev#26618, #G_T#26631, #G_stored#26633, #active#26619, #changed#26644, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_a4df81ad79504605984d2ec1c07d4519(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v31 = 1:v17
            for v32 = 1:v18
                v0[v32,v31] <<min>>= v1[v32,v31]
            end
        end
        v12 .= false
        for v33 = 1:v19
            for v34 = 1:v20
                v12[] |= !isequal(v2[v34,v33],v3[v34,v33])
            end
        end
        v13 .= false
        for v35 = 1:v15
            for v36 = 1:v16
                v13[] |= !isequal(v0[v36,v35],v2[v36,v35])
            end
        end
        v14[] <<Finch.initwrite(false)>>= Finch.or(v12[],v13[])
        return v4,v5,v6,v7,v2,v8,v9,v10,v14,v0,v11
    end
end)

# block kernel 21
# arguments: ##active#26619_in_dense#26625 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26619_in_alt#26630 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26619_in_alt#26630, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fda03eedf76642ed815a2d9657c187f8(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1, 1)))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))

function multi_source_sssp(G, S)
    local D, _changed_26662, _D_prev_26618, _init_arg_26620, _init_arg_26621, _active_26619, D_new, _init_arg_26623, _init_arg_26624, __active_26619_alt_26622, __active_26619_in_dense_26625, _changed_26653, _G_T_26631, _G_stored_26633, __G_T_26631_stored_26632, __G_T_26637_stored_26639, _changed_26644, __D_prev_26618_prev_26645, __active_26619_nnz_26628, __active_26619_use_dense_26626, __active_26619_to_sparse_26627, __active_26619_stored_26629, _push_pull_cost_26634, _push_pull_cost_26635, _push_pull_condition_26636, _short_circuit_27230, ___active_26619_alt_26622_stored_26638, _push_pull_cost_26641, _push_pull_cost_26642, _push_pull_condition_26643, _short_circuit_27363, __D_prev_26618_changed_26648, _D_changed_26652, __active_26619_in_alt_26630
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _changed_26662 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_26662, D, G, ) = kernel_10874dcb0a2b487e8511e33d0539c19b(S, G, D, _changed_26662, finch_size(S, 0), finch_size(S, 1))
    while _changed_26662[]
        _changed_26662 = glam_release!(_changed_26662, glam_args)
        _D_prev_26618 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _init_arg_26620 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_26621 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_prev_26618, _init_arg_26620, _init_arg_26621, D, G, ) = kernel_73a921e721c64a23b37c91880892a592(D, G, _D_prev_26618, _init_arg_26620, _init_arg_26621, finch_size(D, 0), finch_size(D, 1))
        _active_26619 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_26620[]) * Int(_init_arg_26621[]))), Int(_init_arg_26621[])), Int(_init_arg_26620[])))
        _init_arg_26620 = glam_release!(_init_arg_26620, glam_args)
        _init_arg_26621 = glam_release!(_init_arg_26621, glam_args)
        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _init_arg_26623 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_26624 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_prev_26618, _init_arg_26623, _init_arg_26624, D, G, ) = kernel_e6e59b5fc6b645c6b1259e39c3efa671(D, G, _active_26619, _D_prev_26618, D_new, _init_arg_26623, _init_arg_26624, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
        _active_26619 = glam_release!(_active_26619, glam_args)
        D_new = glam_release!(D_new, glam_args)
        __active_26619_alt_26622 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_26623[]) * Int(_init_arg_26624[]))), Int(_init_arg_26624[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_26623[]) + 1)), zeros(Bool, Int(_init_arg_26623[]) * Int(_init_arg_26624[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_26623[])))
        _init_arg_26623 = glam_release!(_init_arg_26623, glam_args)
        _init_arg_26624 = glam_release!(_init_arg_26624, glam_args)
        __active_26619_in_dense_26625 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _changed_26653 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_26619_alt_26622, __active_26619_in_dense_26625, _D_prev_26618, _changed_26653, D, G, ) = kernel_e81d35c8e1894c689d7fa9424388b8ea(__active_26619_alt_26622, _D_prev_26618, D, G, __active_26619_in_dense_26625, _changed_26653)
        while _changed_26653[]
            _changed_26653 = glam_release!(_changed_26653, glam_args)
            _active_26619 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_26618, 0), finch_size(_D_prev_26618, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_26618, 0), finch_size(_D_prev_26618, 1), ))
            (__active_26619_alt_26622, __active_26619_in_dense_26625, _D_prev_26618, _active_26619, D, G, ) = kernel_30c0063e764448248f1d76803978a1e7(_D_prev_26618, D, G, __active_26619_alt_26622, __active_26619_in_dense_26625, _active_26619, D_new, finch_size(_D_prev_26618, 0), finch_size(_D_prev_26618, 1), finch_size(G, 1), finch_size(_active_26619, 0), finch_size(_active_26619, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            D_new = glam_release!(D_new, glam_args)
            _G_T_26631 = glam_transpose(G, (1, 0,))
            _G_stored_26633 = glam_dimension_size(G, 1)
            __G_T_26631_stored_26632 = glam_dimension_size(_G_T_26631, 1)
            __G_T_26637_stored_26639 = glam_dimension_size(_G_T_26631, 1)
            _changed_26644 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_in_dense_26625, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, _changed_26644, D, G, ) = kernel_412b00187eca44899903e2654fb222df(__G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_in_dense_26625, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, D, G, _changed_26644)
            while _changed_26644[]
                _changed_26644 = glam_release!(_changed_26644, glam_args)
                __D_prev_26618_prev_26645 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_26618, 0), finch_size(_D_prev_26618, 1), ))
                (__D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_in_dense_26625, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, D, G, ) = kernel_1dc279d0057f49e4b638b4632266caa6(_D_prev_26618, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_in_dense_26625, _G_T_26631, _G_stored_26633, _active_26619, D, G, __D_prev_26618_prev_26645, finch_size(_D_prev_26618, 0), finch_size(_D_prev_26618, 1))
                if __active_26619_in_dense_26625[]
                    __active_26619_in_dense_26625 = glam_release!(__active_26619_in_dense_26625, glam_args)
                    _active_26619 = glam_release!(_active_26619, glam_args)
                    _active_26619 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_26618, 0), finch_size(_D_prev_26618, 1), ))
                    __active_26619_nnz_26628 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_26619_use_dense_26626 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_26619_to_sparse_26627 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_to_sparse_26627, __active_26619_use_dense_26626, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, D, G, ) = kernel_eb8582b2cf06408e8f09022615f1a3d3(_D_prev_26618, D, __D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, _G_T_26631, _G_stored_26633, G, _active_26619, __active_26619_nnz_26628, __active_26619_use_dense_26626, __active_26619_to_sparse_26627, finch_size(_D_prev_26618, 0), finch_size(_D_prev_26618, 1), finch_size(_active_26619, 0), finch_size(_active_26619, 1))
                    __active_26619_nnz_26628 = glam_release!(__active_26619_nnz_26628, glam_args)
                    if __active_26619_to_sparse_26627[]
                        __active_26619_to_sparse_26627 = glam_release!(__active_26619_to_sparse_26627, glam_args)
                        __active_26619_alt_26622 = glam_release!(__active_26619_alt_26622, glam_args)
                        __active_26619_alt_26622 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_active_26619, 0), finch_size(_active_26619, 1), ))
                        (__D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_use_dense_26626, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, D, G, ) = kernel_89d0b20a09c249879fe7ca9f99f7ae39(_active_26619, __D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_use_dense_26626, _D_prev_26618, _G_T_26631, _G_stored_26633, D, G, __active_26619_alt_26622, finch_size(_active_26619, 0), finch_size(_active_26619, 1))
                    else
                        __active_26619_to_sparse_26627 = glam_release!(__active_26619_to_sparse_26627, glam_args)
                    end
                else
                    __active_26619_in_dense_26625 = glam_release!(__active_26619_in_dense_26625, glam_args)
                    __active_26619_alt_26622 = glam_release!(__active_26619_alt_26622, glam_args)
                    __active_26619_alt_26622 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_D_prev_26618, 0), finch_size(_D_prev_26618, 1), ))
                    (__D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, D, G, ) = kernel_cf67d815815747a79495aa3971689bae(_D_prev_26618, D, __D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, _G_T_26631, _G_stored_26633, _active_26619, G, __active_26619_alt_26622, finch_size(_D_prev_26618, 0), finch_size(_D_prev_26618, 1))
                    __active_26619_stored_26629 = glam_dimension_size(__active_26619_alt_26622, 1)
                    __active_26619_use_dense_26626 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_use_dense_26626, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, D, G, ) = kernel_e9fd9b0216bb4ab694f8ae16f48ffcbf(__active_26619_stored_26629, __active_26619_alt_26622, __D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, D, G, __active_26619_use_dense_26626)
                    __active_26619_stored_26629 = glam_release!(__active_26619_stored_26629, glam_args)
                    if __active_26619_use_dense_26626[]
                        _active_26619 = glam_release!(_active_26619, glam_args)
                        _active_26619 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_26619_alt_26622, 0), finch_size(__active_26619_alt_26622, 1), ))
                        (__D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_use_dense_26626, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, D, G, ) = kernel_d35735079af142df982d358fef076dd8(__active_26619_alt_26622, __D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_use_dense_26626, _D_prev_26618, _G_T_26631, _G_stored_26633, D, G, _active_26619, finch_size(__active_26619_alt_26622, 0), finch_size(__active_26619_alt_26622, 1))
                    end
                end
                __active_26619_in_dense_26625 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_in_dense_26625, __active_26619_use_dense_26626, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, D, G, ) = kernel_e52551f99a8d4d7db26003413240f478(__active_26619_use_dense_26626, __D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, D, G, __active_26619_in_dense_26625)
                if __active_26619_use_dense_26626[]
                    __active_26619_use_dense_26626 = glam_release!(__active_26619_use_dense_26626, glam_args)
                    _push_pull_cost_26634 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_26635 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_condition_26636 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_in_dense_26625, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, _push_pull_condition_26636, D, G, ) = kernel_c13522e6924b423d89d5ae3e966739ad(_active_26619, D, _D_prev_26618, _G_T_26631, __G_T_26631_stored_26632, G, _G_stored_26633, __D_prev_26618_prev_26645, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_in_dense_26625, _push_pull_cost_26634, _push_pull_cost_26635, _push_pull_condition_26636, finch_size(_active_26619, 0), finch_size(_active_26619, 1))
                    _push_pull_cost_26634 = glam_release!(_push_pull_cost_26634, glam_args)
                    _push_pull_cost_26635 = glam_release!(_push_pull_cost_26635, glam_args)
                    if _push_pull_condition_26636[]
                        _push_pull_condition_26636 = glam_release!(_push_pull_condition_26636, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_26619, 0), finch_size(_G_T_26631, 0), ))
                        _short_circuit_27230 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_in_dense_26625, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, D, D_new, G, ) = kernel_ae450b7a74164bb183ed71a652e347aa(_active_26619, _G_T_26631, __D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_in_dense_26625, _D_prev_26618, _G_stored_26633, D, G, D_new, _short_circuit_27230, finch_size(_active_26619, 0), finch_size(_active_26619, 1), finch_size(_G_T_26631, 0))
                        _short_circuit_27230 = glam_release!(_short_circuit_27230, glam_args)
                    else
                        _push_pull_condition_26636 = glam_release!(_push_pull_condition_26636, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_26619, 0), finch_size(G, 1), ))
                        (__D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_in_dense_26625, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, D, D_new, G, ) = kernel_033f0b6750cc47f9a91ebf74a5b65371(_active_26619, G, __D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_in_dense_26625, _D_prev_26618, _G_T_26631, _G_stored_26633, D, D_new, finch_size(_active_26619, 0), finch_size(_active_26619, 1), finch_size(G, 1))
                    end
                else
                    __active_26619_use_dense_26626 = glam_release!(__active_26619_use_dense_26626, glam_args)
                    (__D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_in_dense_26625, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, D, G, ) = kernel_e5c29035e75a48fb970db345fbe44a00(__active_26619_alt_26622, D, _D_prev_26618, __D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_in_dense_26625, _G_T_26631, _G_stored_26633, _active_26619, G, finch_size(__active_26619_alt_26622, 0), finch_size(__active_26619_alt_26622, 1))
                    ___active_26619_alt_26622_stored_26638 = glam_dimension_size(__active_26619_alt_26622, 1)
                    _push_pull_cost_26641 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_26642 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_condition_26643 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_in_dense_26625, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, _push_pull_condition_26643, D, G, ) = kernel_1143bb3f9d184cb496278ec4ee011f28(__active_26619_alt_26622, _G_T_26631, ___active_26619_alt_26622_stored_26638, __G_T_26637_stored_26639, G, _G_stored_26633, __D_prev_26618_prev_26645, __G_T_26631_stored_26632, __active_26619_in_dense_26625, _D_prev_26618, _active_26619, D, _push_pull_cost_26641, _push_pull_cost_26642, _push_pull_condition_26643)
                    ___active_26619_alt_26622_stored_26638 = glam_release!(___active_26619_alt_26622_stored_26638, glam_args)
                    _push_pull_cost_26641 = glam_release!(_push_pull_cost_26641, glam_args)
                    _push_pull_cost_26642 = glam_release!(_push_pull_cost_26642, glam_args)
                    if _push_pull_condition_26643[]
                        _push_pull_condition_26643 = glam_release!(_push_pull_condition_26643, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_26619_alt_26622, 0), finch_size(_G_T_26631, 0), ))
                        _short_circuit_27363 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_in_dense_26625, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, D, D_new, G, ) = kernel_9e761ca5e2304b1eb9edef0f5a80f900(__active_26619_alt_26622, _G_T_26631, __D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_in_dense_26625, _D_prev_26618, _G_stored_26633, _active_26619, D, G, D_new, _short_circuit_27363, finch_size(__active_26619_alt_26622, 0), finch_size(__active_26619_alt_26622, 1), finch_size(_G_T_26631, 0))
                        _short_circuit_27363 = glam_release!(_short_circuit_27363, glam_args)
                    else
                        _push_pull_condition_26643 = glam_release!(_push_pull_condition_26643, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_26619_alt_26622, 0), finch_size(G, 1), ))
                        (__D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_in_dense_26625, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, D, D_new, G, ) = kernel_8124413a9f33462581d8f415478204d6(__active_26619_alt_26622, G, __D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_in_dense_26625, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, D, D_new, finch_size(__active_26619_alt_26622, 0), finch_size(__active_26619_alt_26622, 1), finch_size(G, 1))
                    end
                end
                __D_prev_26618_changed_26648 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _D_changed_26652 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _changed_26644 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_in_dense_26625, _D_prev_26618, _G_T_26631, _G_stored_26633, _active_26619, _changed_26644, D, G, ) = kernel_a4df81ad79504605984d2ec1c07d4519(D, D_new, _D_prev_26618, __D_prev_26618_prev_26645, __G_T_26631_stored_26632, __G_T_26637_stored_26639, __active_26619_alt_26622, __active_26619_in_dense_26625, _G_T_26631, _G_stored_26633, _active_26619, G, __D_prev_26618_changed_26648, _D_changed_26652, _changed_26644, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_D_prev_26618, 0), finch_size(_D_prev_26618, 1))
                __D_prev_26618_changed_26648 = glam_release!(__D_prev_26618_changed_26648, glam_args)
                __D_prev_26618_prev_26645 = glam_release!(__D_prev_26618_prev_26645, glam_args)
                _D_changed_26652 = glam_release!(_D_changed_26652, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_26644 = glam_release!(_changed_26644, glam_args)
            break
        end
        _changed_26653 = glam_release!(_changed_26653, glam_args)
        __active_26619_in_alt_26630 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_26619_in_alt_26630, D, ) = kernel_fda03eedf76642ed815a2d9657c187f8(__active_26619_in_dense_26625, D, __active_26619_in_alt_26630)
        __active_26619_alt_26622 = glam_release!(__active_26619_alt_26622, glam_args)
        __active_26619_in_dense_26625 = glam_release!(__active_26619_in_dense_26625, glam_args)
        _D_prev_26618 = glam_release!(_D_prev_26618, glam_args)
        _active_26619 = glam_release!(_active_26619, glam_args)
        if __active_26619_in_alt_26630[]
            __active_26619_in_alt_26630 = glam_release!(__active_26619_in_alt_26630, glam_args)
        else
            __active_26619_in_alt_26630 = glam_release!(__active_26619_in_alt_26630, glam_args)
        end
        break
    end
    _changed_26662 = glam_release!(_changed_26662, glam_args)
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
