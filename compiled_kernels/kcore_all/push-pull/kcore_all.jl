module Glam_kcore_all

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#49447 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#49447, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_5705792955e04bcc937d6e598a20f57d(v0,v1)
        v1 .= 0
        v1[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v0
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#49449 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#49449, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
        v8 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_c9f7ad10b0c74408ba0d705d86324375(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v11)
        v2 .= 0
        for v12 = 1:v7
            for v13 = 1:v8
                v2[v12] += v0[v13,v12]
            end
        end
        v3 .= false
        for v14 = 1:v10
            v3[v14] <<Finch.initwrite(false)>>= (v2[v14] > 0)
        end
        v4 .= 0
        for v15 = 1:v11
            v4[] += v3[v15]
        end
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= 0
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v4[] > 0)
        return v6,v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 2
# arguments: k :: FiberTensorFType(ElementLevelFType(fv=0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#49450 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#49452 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #condition#49450, #init_arg#49452, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = 1
        v18 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_c93064fae9bc461e8b5ea46e415a255d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
        v0[] += 1
        v13 .= false
        for v25 = 1:v17
            if !isequal(isequal(v1[v25],v0[]),false)
                v13[v25] <<Finch.initwrite(false)>>= isequal(v1[v25],v0[])
            end
        end
        v14 .= 0
        for v26 = 1:v24
            v14[] += v13[v26]
        end
        for v27 = 1:v18
            if v2[v27]
                v3[v27] := v0[]
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v4,v5,v6,v7,v8,v9,v10,v15,v16,v11,v3,v1,v13,v14,v0,v2,v12
    end
end)

# block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#49450 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#49460 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #condition#49450, #init_arg#49460, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_818a00035f2c42a780f10c3405fb4642(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= true
        v18 .= 0
        v18[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v18,v9,v17,v10,v11,v12,v0,v13,v14,v15,v16
    end
end)

# block kernel 4
# arguments: ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#49450 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #condition#49450, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a58b0bc5579d4002a59b90b10798476e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= false
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 5
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_count#49441 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = 1
    Finch.@finch_kernel function kernel_76d255f5180145d1903bbd8fc9a128a0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v19 .= 0
        v19[] <<Finch.initwrite(0)>>= (v0[] - v1[])
        for v30 = 1:v21
            v2[v30] &= !(v3[v30])
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v3,v18,v2,v19
    end
end)

# block kernel 6
# arguments: #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#49471 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#49474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#49475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#49476 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #push_pull_condition#49476, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ff0e6f7db5dc4cb89045c1eeb66d3c43(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v19[] <= v20[])
        return v3,v6,v7,v8,v9,v0,v5,v10,v11,v21,v12,v13,v4,v14,v15,v16,v17,v1,v18
    end
end)

# block kernel 7
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, delta, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_80d2c877d1874cea9f41b143cb63a366(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0
        for v30 = 1:v20
            if !isequal(v2[v30],false)
                for v31 = 1:v19
                    v18[v30] += Finch.and(Finch.and(v0[Finch.follow(v31)],v1[v31,v30]),v2[v30])
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14,v15,v18,v16,v2,v17
    end
end)

# block kernel 8
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, delta, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_12e17d5da23143d795fb2fd0e961da7a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= 0
        for v30 = 1:v19
            if !isequal(v0[v30],false)
                for v31 = 1:v21
                    v18[v31] += Finch.and(Finch.and(v0[v30],v1[v31,v30]),v2[v31])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1,v14,v15,v18,v16,v2,v17
    end
end)

# block kernel 9
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#49442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#49450 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #condition#49450, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = 1
        v33 = 1
    Finch.@finch_kernel function kernel_546dee97b89b4b2bb661422da20274cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v33)
        v18 .= 0
        for v34 = 1:v22
            v18[v34] <<Finch.initwrite(0)>>= ifelse(v0[v34],(v1[v34] - v2[v34]),0)
        end
        v19 .= false
        for v35 = 1:v22
            if !isequal(Finch.and(v0[v35],(v18[v35] <= v3[])),false)
                v19[v35] <<Finch.initwrite(false)>>= Finch.and(v0[v35],(v18[v35] <= v3[]))
            end
        end
        v20 .= 0
        for v36 = 1:v33
            v20[] += v19[v36]
        end
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v20[] > 0)
        return v4,v5,v6,v7,v8,v9,v10,v21,v11,v12,v13,v14,v15,v16,v18,v19,v20,v3,v0,v17
    end
end)

# block kernel 10
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_count#49441 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_8f201013caf642e78eaa4f2012f4434a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= 0
        v19[] <<Finch.initwrite(0)>>= (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 11
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#49456 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#49454 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#49455 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_to_sparse#49455, #remaining_use_dense#49454, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_e3bd3b72c70344108b9aa5c83a0998dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v30 = 1:v21
            v0[v30] &= !(v1[v30])
        end
        v17 .= 0
        for v31 = 1:v20
            v17[] += !isequal(v0[v31],false)
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > (0.1 * finch_size(v0,0)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v10,v19,v18,v11,v12,v13,v14,v15,v0,v16
    end
end)

# block kernel 12
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#49454 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_use_dense#49454, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
    Finch.@finch_kernel function kernel_1127ea11e31e47cfbd9cb92e178a657e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            if !isequal(v0[v28],false)
                v17[v28] <<Finch.initwrite(false)>>= v0[v28]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v17,v10,v11,v12,v13,v14,v15,v0,v16
    end
end)

# block kernel 13
# arguments: #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = 1
    Finch.@finch_kernel function kernel_d209ad27a2cc41d78130c9aba104c794(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        for v27 = 1:v18
            v0[v27] &= !(v1[v27])
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 14
# arguments: #remaining_stored#49457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#49454 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_use_dense#49454, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_126015adf83445ad96ff9ba5a029f904(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v18,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 15
# arguments: #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#49454 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_use_dense#49454, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = 1
    Finch.@finch_kernel function kernel_1fdd53870ed6458788f410db24a6cfea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            v17[v28] <<Finch.initwrite(false)>>= v0[v28]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v17,v16
    end
end)

# block kernel 16
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#49456 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#49454 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#49455 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_to_sparse#49455, #remaining_use_dense#49454, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_74f84949f66645f8a9e99bc216ebfc0a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v30 = 1:v21
            v0[v30] &= !(v1[v30])
        end
        v17 .= 0
        for v31 = 1:v20
            v17[] += !isequal(v0[v31],false)
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > (0.1 * finch_size(v0,0)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v19,v18,v12,v13,v14,v1,v15,v0,v16
    end
end)

# block kernel 17
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#49454 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_use_dense#49454, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_1127ea11e31e47cfbd9cb92e178a657e

# block kernel 18
# arguments: #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = 1
    Finch.@finch_kernel function kernel_760f5d888baa427ea53b435e1604417c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        for v27 = 1:v18
            v0[v27] &= !(v1[v27])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v1,v14,v15,v16
    end
end)

# block kernel 19
# arguments: #remaining_stored#49457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#49454 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_use_dense#49454, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_126015adf83445ad96ff9ba5a029f904

# block kernel 20
# arguments: #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#49454 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_use_dense#49454, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_1fdd53870ed6458788f410db24a6cfea

# block kernel 21
# arguments: #remaining_use_dense#49454 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, #remaining_use_dense#49454, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6012de17374c4c939fd04b929c37d774(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v18,v0,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 22
# arguments: #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#49480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#49481 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#49482 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #push_pull_condition#49482, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_62202bbd8f224017a255343a63b76559(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v6,v3,v7,v8,v9,v0,v5,v2,v10,v20,v11,v12,v4,v13,v14,v15,v16,v1,v17
    end
end)

# block kernel 23
# arguments: #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_882ee72765284c35b2fccfac4bd944ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0
        for v30 = 1:v20
            if !isequal(v2[v30],false)
                for v31 = 1:v19
                    v18[v30] += Finch.and(Finch.and(v0[v31],v1[v31,v30]),v2[v30])
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v0,v9,v10,v11,v12,v13,v14,v18,v15,v16,v2,v17
    end
end)

# block kernel 24
# arguments: #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_6ff25b4dc552426da16d33963d06f1da(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= 0
        for v30 = 1:v19
            if !isequal(v0[v30],false)
                for v31 = 1:v21
                    v18[v31] += Finch.and(Finch.and(v0[v30],v1[v31,v30]),v2[v31])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v1,v13,v14,v18,v15,v16,v2,v17
    end
end)

# block kernel 25
# arguments: #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#49484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#49487 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#49488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#49489 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #push_pull_condition#49489, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f3462460a44a4a159e1a2e7783ef8237(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v19[] <= v20[])
        return v6,v7,v3,v8,v9,v0,v5,v10,v11,v21,v12,v13,v4,v14,v15,v16,v17,v1,v18
    end
end)

# block kernel 26
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_d1e8809104f84f0f9980346893fed659(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0
        for v30 = 1:v20
            if !isequal(v2[v30],false)
                for v31 = 1:v19
                    v18[v30] += Finch.and(Finch.and(v0[Finch.follow(v31)],v1[v31,v30]),v2[v30])
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14,v15,v18,v0,v16,v2,v17
    end
end)

# block kernel 27
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_00a4fc9a5c4543df8da192ee289d1654(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= 0
        for v30 = 1:v19
            if !isequal(v0[v30],false)
                for v31 = 1:v21
                    v18[v31] += Finch.and(Finch.and(v0[v30],v1[v31,v30]),v2[v31])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1,v14,v15,v18,v0,v16,v2,v17
    end
end)

# block kernel 28
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#49442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #degree#49442, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_43d91b08d0d1441d86a45ba24fd8f34c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31)
        v19 .= 0
        for v32 = 1:v20
            v19[v32] <<Finch.initwrite(0)>>= ifelse(v0[v32],(v1[v32] - v2[v32]),0)
        end
        v1 .= 0
        for v33 = 1:v31
            v1[v33] <<Finch.initwrite(0)>>= v19[v33]
        end
        return v3,v4,v5,v6,v7,v8,v9,v19,v10,v11,v12,v13,v14,v15,v1,v16,v17,v0,v18
    end
end)

# block kernel 29
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#49442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#49464 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#49462 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#49463 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_to_sparse#49463, #frontier_use_dense#49462, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_959d6f671c4146c29f65f63bca5da7f9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v31)
        v17 .= false
        for v32 = 1:v21
            v17[v32] <<Finch.initwrite(false)>>= Finch.and(v0[v32],(v1[v32] <= v2[]))
        end
        v18 .= 0
        for v33 = 1:v31
            v18[] += !isequal(v17[v33],false)
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > (0.1 * finch_size(v17,0)))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v3,v4,v5,v6,v7,v8,v9,v17,v20,v19,v10,v11,v12,v13,v14,v15,v2,v0,v16
    end
end)

# block kernel 30
# arguments: #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#49462 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_use_dense#49462, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
    Finch.@finch_kernel function kernel_d2bcbaeca75e4d63a5f9f33d867dcddb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            if !isequal(v0[v28],false)
                v17[v28] <<Finch.initwrite(false)>>= v0[v28]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v17,v14,v15,v16
    end
end)

# block kernel 31
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#49442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
    Finch.@finch_kernel function kernel_f723deb356164fc291cc7f53ab870358(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v29 = 1:v18
            if !isequal(Finch.and(v0[v29],(v1[v29] <= v2[])),false)
                v17[v29] <<Finch.initwrite(false)>>= Finch.and(v0[v29],(v1[v29] <= v2[]))
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v2,v0,v16
    end
end)

# block kernel 32
# arguments: #frontier_stored#49465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#49462 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_use_dense#49462, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_332c3b6b5ff948ebb41c038e1b03a0f1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v18,v10,v11,v12,v13,v14,v1,v15,v16,v17
    end
end)

# block kernel 33
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#49462 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_use_dense#49462, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = 1
    Finch.@finch_kernel function kernel_f238cc185e2d4f3691724186b9112d86(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            v17[v28] <<Finch.initwrite(false)>>= v0[v28]
        end
        return v1,v2,v3,v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16
    end
end)

# block kernel 34
# arguments: #frontier_use_dense#49462 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fdab91a875fd4a0cbfeb0328dca72df9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v18,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 35
# arguments: #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##remaining_alt#49451_stored#49491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#49494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#49495 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#49496 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #push_pull_condition#49496, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cf34119888fd4f5e891d11c56b68b202(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),v1[]),1) * max(min(finch_size(v2,0),v3[]),1))
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v19[] <= v20[])
        return v6,v7,v8,v3,v9,v0,v5,v2,v10,v21,v11,v12,v4,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 36
# arguments: #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_8e6c98d1ad024a1f9db363ce1da16275(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0
        for v30 = 1:v20
            if !isequal(v2[v30],false)
                for v31 = 1:v19
                    v18[v30] += Finch.and(Finch.and(v0[v31],v1[v31,v30]),v2[v30])
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v0,v9,v2,v10,v11,v12,v13,v18,v14,v15,v16,v17
    end
end)

# block kernel 37
# arguments: #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_287a856a02844b30a1649c7e64839996(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= 0
        for v30 = 1:v19
            if !isequal(v0[v30],false)
                for v31 = 1:v21
                    v18[v31] += Finch.and(Finch.and(v0[v30],v1[v31,v30]),v2[Finch.follow(v31)])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v2,v11,v1,v12,v13,v18,v14,v15,v16,v17
    end
end)

# block kernel 38
# arguments: #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##remaining_alt#49451_stored#49498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#49499 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#49502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#49503 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#49504 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #push_pull_condition#49504, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bf7ae3ad081f47fcaf04bedbd664774b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),v1[]),1) * max(min(v2[],v3[]),1))
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v20[] <= v21[])
        return v6,v7,v8,v9,v3,v0,v5,v10,v11,v22,v12,v13,v4,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 39
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_c612e10b8b5140e298ba176afa7a1823(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0
        for v30 = 1:v20
            if !isequal(v2[v30],false)
                for v31 = 1:v19
                    v18[v30] += Finch.and(Finch.and(v0[Finch.follow(v31)],v1[v31,v30]),v2[v30])
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v9,v10,v2,v11,v12,v13,v14,v18,v0,v15,v16,v17
    end
end)

# block kernel 40
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_ddd0f21b2ba649aa8b8eb21a98fb681b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= 0
        for v30 = 1:v19
            if !isequal(v0[v30],false)
                for v31 = 1:v21
                    v18[v31] += Finch.and(Finch.and(v0[v30],v1[v31,v30]),v2[Finch.follow(v31)])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v2,v12,v1,v13,v14,v18,v0,v15,v16,v17
    end
end)

# block kernel 41
# arguments: #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#49442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #degree#49442, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_fc063ddbf4df475eb690770c6dc7ff3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31)
        v19 .= 0
        for v32 = 1:v20
            v19[v32] <<Finch.initwrite(0)>>= ifelse(v0[v32],(v1[v32] - v2[v32]),0)
        end
        v1 .= 0
        for v33 = 1:v31
            v1[v33] <<Finch.initwrite(0)>>= v19[v33]
        end
        return v3,v4,v5,v6,v7,v8,v9,v19,v10,v11,v0,v12,v13,v14,v1,v15,v16,v17,v18
    end
end)

# block kernel 42
# arguments: #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#49442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#49468 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#49466 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#49467 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_to_sparse#49467, #frontier_use_dense#49466, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_c669fce6094543d3838c281f3c126fb3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v31)
        v17 .= false
        for v32 = 1:v21
            v17[v32] <<Finch.initwrite(false)>>= Finch.and(v0[v32],(v1[v32] <= v2[]))
        end
        v18 .= 0
        for v33 = 1:v31
            v18[] += !isequal(v17[v33],false)
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > (0.1 * finch_size(v17,0)))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v3,v4,v5,v6,v7,v8,v9,v17,v20,v19,v0,v10,v11,v12,v13,v14,v2,v15,v16
    end
end)

# block kernel 43
# arguments: #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#49466 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_use_dense#49466, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_d2bcbaeca75e4d63a5f9f33d867dcddb

# block kernel 44
# arguments: #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#49442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
    Finch.@finch_kernel function kernel_05f9060d12e8467ebf2bddd8dc9b8336(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v29 = 1:v18
            if !isequal(Finch.and(v0[v29],(v1[v29] <= v2[])),false)
                v17[v29] <<Finch.initwrite(false)>>= Finch.and(v0[v29],(v1[v29] <= v2[]))
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v17,v2,v15,v16
    end
end)

# block kernel 45
# arguments: #frontier_stored#49469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#49466 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_use_dense#49466, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_332c3b6b5ff948ebb41c038e1b03a0f1

# block kernel 46
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#49466 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_use_dense#49466, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_f238cc185e2d4f3691724186b9112d86

# block kernel 47
# arguments: #frontier_use_dense#49466 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_fdab91a875fd4a0cbfeb0328dca72df9

# block kernel 48
# arguments: #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = 1
    Finch.@finch_kernel function kernel_35e86313dd024bf280abe80afdac8a9d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        for v29 = 1:v19
            v18[] += v0[v29]
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v18,v15,v16,v17
    end
end)

# block kernel 49
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = 1
    Finch.@finch_kernel function kernel_4e6e35d517034948ad49969688a04642(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        for v29 = 1:v19
            v18[] += v0[v29]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v18,v15,v16,v17
    end
end)

# block kernel 50
# arguments: frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#49459 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#49450 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #condition#49450, #frontier_alt#49459, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_dense#49453, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d2ef68a3292a47f59cd8be68a7af485c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v4,v5,v6,v7,v19,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18
    end
end)

# block kernel 51
# arguments: #remaining_in_dense#49453 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_alt#49458 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_in_dense#49461, #remaining_alt#49451, #remaining_in_alt#49458, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f1e07c0859e3407eb79ba9170a99d176(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 52
# arguments: #remaining_alt#49451 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#49461 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #frontier_in_dense#49461, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_9b4b8e1244bc4adaa2da0e45952d4bf2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v23 = 1:v15
            v14[v23] <<Finch.initwrite(false)>>= v0[v23]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v13
    end
end)

# block kernel 53
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#49470_stored#49472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49477_stored#49478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49483_stored#49485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49490_stored#49492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#49497_stored#49500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#49470 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#49473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#49449 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#49470_stored#49472, ##G_T#49477_stored#49478, ##G_T#49483_stored#49485, ##G_T#49490_stored#49492, ##G_T#49497_stored#49500, #G_T#49470, #G_stored#49473, #condition#49449, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b109547206234f5db4e21088855ddbc1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v4,v5,v6,v7,v13,v8,v9,v10,v11,v12,v0
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))

function kcore_all(G)
    local _init_arg_49447, decomp, degree, remaining, remaining_count, k, _condition_49449, _G_T_49470, _G_stored_49473, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, frontier, frontier_count, _condition_49450, _init_arg_49452, _remaining_alt_49451, _remaining_in_dense_49453, _init_arg_49460, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_count_49441, _frontier_stored_49471, _push_pull_cost_49474, _push_pull_cost_49475, _push_pull_condition_49476, delta, _degree_49442, _remaining_nnz_49456, _remaining_use_dense_49454, _remaining_to_sparse_49455, _remaining_stored_49457, _push_pull_cost_49480, _push_pull_cost_49481, _push_pull_condition_49482, _frontier_stored_49484, _push_pull_cost_49487, _push_pull_cost_49488, _push_pull_condition_49489, _frontier_nnz_49464, _frontier_use_dense_49462, _frontier_to_sparse_49463, _frontier_stored_49465, __remaining_alt_49451_stored_49491, _push_pull_cost_49494, _push_pull_cost_49495, _push_pull_condition_49496, __remaining_alt_49451_stored_49498, _frontier_stored_49499, _push_pull_cost_49502, _push_pull_cost_49503, _push_pull_condition_49504, _frontier_nnz_49468, _frontier_use_dense_49466, _frontier_to_sparse_49467, _frontier_stored_49469, _remaining_in_alt_49458
    glam_args = (G, )
    _init_arg_49447 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_49447, G, ) = kernel_5705792955e04bcc937d6e598a20f57d(G, _init_arg_49447)
    decomp = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_49447[]))), Int(_init_arg_49447[])))
    _init_arg_49447 = glam_release!(_init_arg_49447, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    k = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_49449 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_49449, G, decomp, degree, k, remaining, remaining_count, ) = kernel_c9f7ad10b0c74408ba0d705d86324375(G, decomp, degree, remaining, remaining_count, k, _condition_49449, finch_size(G, 0), finch_size(G, 1), finch_size(degree, 0), finch_size(remaining, 0))
    _G_T_49470 = glam_transpose(G, (1, 0,))
    _G_stored_49473 = glam_dimension_size(G, 1)
    __G_T_49470_stored_49472 = glam_dimension_size(_G_T_49470, 1)
    __G_T_49477_stored_49478 = glam_dimension_size(_G_T_49470, 1)
    __G_T_49483_stored_49485 = glam_dimension_size(_G_T_49470, 1)
    __G_T_49490_stored_49492 = glam_dimension_size(_G_T_49470, 1)
    __G_T_49497_stored_49500 = glam_dimension_size(_G_T_49470, 1)
    while _condition_49449[]
        _condition_49449 = glam_release!(_condition_49449, glam_args)
        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(degree, 0), ))
        frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_49450 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_49452 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _condition_49450, _init_arg_49452, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_c93064fae9bc461e8b5ea46e415a255d(k, degree, remaining, decomp, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, G, remaining_count, frontier, frontier_count, _condition_49450, _init_arg_49452, finch_size(degree, 0), finch_size(remaining, 0), finch_size(frontier, 0))
        _remaining_alt_49451 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_49452[]))), Int(_init_arg_49452[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_49452[])), Finch.PlusOneVector(Int64[])))
        _init_arg_49452 = glam_release!(_init_arg_49452, glam_args)
        _remaining_in_dense_49453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_49460 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _condition_49450, _init_arg_49460, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_818a00035f2c42a780f10c3405fb4642(frontier, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _condition_49450, _remaining_alt_49451, G, decomp, degree, frontier_count, k, remaining, remaining_count, _remaining_in_dense_49453, _init_arg_49460)
        _frontier_alt_49459 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_49460[]))), Int(_init_arg_49460[])))
        _init_arg_49460 = glam_release!(_init_arg_49460, glam_args)
        _frontier_in_dense_49461 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _condition_49450, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_a58b0bc5579d4002a59b90b10798476e(__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _condition_49450, _frontier_alt_49459, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, _frontier_in_dense_49461)
        while _condition_49450[]
            _condition_49450 = glam_release!(_condition_49450, glam_args)
            _remaining_count_49441 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            glam_release!(remaining_count, glam_args)
            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_76d255f5180145d1903bbd8fc9a128a0(remaining_count, frontier_count, remaining, frontier, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, k, _remaining_count_49441, finch_size(frontier, 0))
            frontier_count = glam_release!(frontier_count, glam_args)
            _frontier_stored_49471 = glam_dimension_size(frontier, 0)
            _push_pull_cost_49474 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _push_pull_cost_49475 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _push_pull_condition_49476 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _push_pull_condition_49476, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_ff0e6f7db5dc4cb89045c1eeb66d3c43(_G_T_49470, remaining, _frontier_stored_49471, __G_T_49470_stored_49472, G, _G_stored_49473, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, decomp, degree, frontier, k, remaining_count, _push_pull_cost_49474, _push_pull_cost_49475, _push_pull_condition_49476)
            _frontier_stored_49471 = glam_release!(_frontier_stored_49471, glam_args)
            _push_pull_cost_49474 = glam_release!(_push_pull_cost_49474, glam_args)
            _push_pull_cost_49475 = glam_release!(_push_pull_cost_49475, glam_args)
            if _push_pull_condition_49476[]
                _push_pull_condition_49476 = glam_release!(_push_pull_condition_49476, glam_args)
                delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_49470, 0), ))
                (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, delta, k, remaining, remaining_count, ) = kernel_80d2c877d1874cea9f41b143cb63a366(frontier, _G_T_49470, remaining, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_49470, 0))
                frontier = glam_release!(frontier, glam_args)
            else
                _push_pull_condition_49476 = glam_release!(_push_pull_condition_49476, glam_args)
                delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, delta, k, remaining, remaining_count, ) = kernel_12e17d5da23143d795fb2fd0e961da7a(frontier, G, remaining, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                frontier = glam_release!(frontier, glam_args)
            end
            _degree_49442 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
            frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_49450 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(degree, glam_args)
            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _condition_49450, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_546dee97b89b4b2bb661422da20274cf(remaining, degree, delta, k, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, remaining_count, _degree_49442, frontier, frontier_count, _condition_49450, finch_size(remaining, 0), finch_size(frontier, 0))
            delta = glam_release!(delta, glam_args)
            while _condition_49450[]
                _condition_49450 = glam_release!(_condition_49450, glam_args)
                _remaining_count_49441 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                glam_release!(remaining_count, glam_args)
                (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8f201013caf642e78eaa4f2012f4434a(remaining_count, frontier_count, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, _remaining_count_49441)
                frontier_count = glam_release!(frontier_count, glam_args)
                if _frontier_in_dense_49461[]
                    if _remaining_in_dense_49453[]
                        _remaining_in_dense_49453 = glam_release!(_remaining_in_dense_49453, glam_args)
                        _remaining_nnz_49456 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_49454 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_49455 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_to_sparse_49455, _remaining_use_dense_49454, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e3bd3b72c70344108b9aa5c83a0998dd(remaining, _frontier_alt_49459, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_in_dense_49461, _remaining_alt_49451, G, decomp, degree, frontier, k, remaining_count, _remaining_nnz_49456, _remaining_use_dense_49454, _remaining_to_sparse_49455, finch_size(remaining, 0), finch_size(_frontier_alt_49459, 0))
                        _remaining_nnz_49456 = glam_release!(_remaining_nnz_49456, glam_args)
                        if _remaining_to_sparse_49455[]
                            _remaining_to_sparse_49455 = glam_release!(_remaining_to_sparse_49455, glam_args)
                            _remaining_alt_49451 = glam_release!(_remaining_alt_49451, glam_args)
                            _remaining_alt_49451 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_use_dense_49454, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1127ea11e31e47cfbd9cb92e178a657e(remaining, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_use_dense_49454, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_49451, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_49455 = glam_release!(_remaining_to_sparse_49455, glam_args)
                        end
                    else
                        _remaining_in_dense_49453 = glam_release!(_remaining_in_dense_49453, glam_args)
                        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_d209ad27a2cc41d78130c9aba104c794(_remaining_alt_49451, _frontier_alt_49459, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_in_dense_49461, G, decomp, degree, frontier, k, remaining, remaining_count, finch_size(_frontier_alt_49459, 0))
                        _remaining_stored_49457 = glam_dimension_size(_remaining_alt_49451, 0)
                        _remaining_use_dense_49454 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_use_dense_49454, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_126015adf83445ad96ff9ba5a029f904(_remaining_stored_49457, _remaining_alt_49451, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_49454)
                        _remaining_stored_49457 = glam_release!(_remaining_stored_49457, glam_args)
                        if _remaining_use_dense_49454[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_49451, 0), ))
                            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_use_dense_49454, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1fdd53870ed6458788f410db24a6cfea(_remaining_alt_49451, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_use_dense_49454, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_49451, 0))
                        end
                    end
                else
                    if _remaining_in_dense_49453[]
                        _remaining_in_dense_49453 = glam_release!(_remaining_in_dense_49453, glam_args)
                        _remaining_nnz_49456 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_49454 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_49455 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_to_sparse_49455, _remaining_use_dense_49454, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_74f84949f66645f8a9e99bc216ebfc0a(remaining, frontier, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, G, decomp, degree, k, remaining_count, _remaining_nnz_49456, _remaining_use_dense_49454, _remaining_to_sparse_49455, finch_size(remaining, 0), finch_size(frontier, 0))
                        _remaining_nnz_49456 = glam_release!(_remaining_nnz_49456, glam_args)
                        if _remaining_to_sparse_49455[]
                            _remaining_to_sparse_49455 = glam_release!(_remaining_to_sparse_49455, glam_args)
                            _remaining_alt_49451 = glam_release!(_remaining_alt_49451, glam_args)
                            _remaining_alt_49451 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_use_dense_49454, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1127ea11e31e47cfbd9cb92e178a657e(remaining, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_use_dense_49454, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_49451, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_49455 = glam_release!(_remaining_to_sparse_49455, glam_args)
                        end
                    else
                        _remaining_in_dense_49453 = glam_release!(_remaining_in_dense_49453, glam_args)
                        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_760f5d888baa427ea53b435e1604417c(_remaining_alt_49451, frontier, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, G, decomp, degree, k, remaining, remaining_count, finch_size(frontier, 0))
                        _remaining_stored_49457 = glam_dimension_size(_remaining_alt_49451, 0)
                        _remaining_use_dense_49454 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_use_dense_49454, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_126015adf83445ad96ff9ba5a029f904(_remaining_stored_49457, _remaining_alt_49451, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_49454)
                        _remaining_stored_49457 = glam_release!(_remaining_stored_49457, glam_args)
                        if _remaining_use_dense_49454[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_49451, 0), ))
                            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_use_dense_49454, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1fdd53870ed6458788f410db24a6cfea(_remaining_alt_49451, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_use_dense_49454, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_49451, 0))
                        end
                    end
                end
                _remaining_in_dense_49453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, _remaining_use_dense_49454, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_6012de17374c4c939fd04b929c37d774(_remaining_use_dense_49454, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_49453)
                if _remaining_use_dense_49454[]
                    _remaining_use_dense_49454 = glam_release!(_remaining_use_dense_49454, glam_args)
                    if _frontier_in_dense_49461[]
                        _push_pull_cost_49480 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_49481 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_49482 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _push_pull_condition_49482, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_62202bbd8f224017a255343a63b76559(_G_T_49470, remaining, _frontier_alt_49459, __G_T_49477_stored_49478, G, _G_stored_49473, __G_T_49470_stored_49472, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, decomp, degree, frontier, k, remaining_count, _push_pull_cost_49480, _push_pull_cost_49481, _push_pull_condition_49482)
                        _push_pull_cost_49480 = glam_release!(_push_pull_cost_49480, glam_args)
                        _push_pull_cost_49481 = glam_release!(_push_pull_cost_49481, glam_args)
                        if _push_pull_condition_49482[]
                            _push_pull_condition_49482 = glam_release!(_push_pull_condition_49482, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_49470, 0), ))
                            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_882ee72765284c35b2fccfac4bd944ca(_frontier_alt_49459, _G_T_49470, remaining, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_stored_49473, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_49459, 0), finch_size(_G_T_49470, 0))
                        else
                            _push_pull_condition_49482 = glam_release!(_push_pull_condition_49482, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_6ff25b4dc552426da16d33963d06f1da(_frontier_alt_49459, G, remaining, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_49459, 0), finch_size(G, 1))
                        end
                    else
                        _frontier_stored_49484 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_49487 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_49488 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_49489 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _push_pull_condition_49489, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f3462460a44a4a159e1a2e7783ef8237(_G_T_49470, remaining, _frontier_stored_49484, __G_T_49483_stored_49485, G, _G_stored_49473, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, decomp, degree, frontier, k, remaining_count, _push_pull_cost_49487, _push_pull_cost_49488, _push_pull_condition_49489)
                        _frontier_stored_49484 = glam_release!(_frontier_stored_49484, glam_args)
                        _push_pull_cost_49487 = glam_release!(_push_pull_cost_49487, glam_args)
                        _push_pull_cost_49488 = glam_release!(_push_pull_cost_49488, glam_args)
                        if _push_pull_condition_49489[]
                            _push_pull_condition_49489 = glam_release!(_push_pull_condition_49489, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_49470, 0), ))
                            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_d1e8809104f84f0f9980346893fed659(frontier, _G_T_49470, remaining, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_49470, 0))
                        else
                            _push_pull_condition_49489 = glam_release!(_push_pull_condition_49489, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_00a4fc9a5c4543df8da192ee289d1654(frontier, G, remaining, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                        end
                    end
                    _degree_49442 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
                    (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _degree_49442, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_43d91b08d0d1441d86a45ba24fd8f34c(remaining, degree, delta, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, frontier, k, remaining_count, _degree_49442, finch_size(remaining, 0), finch_size(_degree_49442, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_49461[]
                        _frontier_in_dense_49461 = glam_release!(_frontier_in_dense_49461, glam_args)
                        _frontier_alt_49459 = glam_release!(_frontier_alt_49459, glam_args)
                        _frontier_alt_49459 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(remaining, 0), ))
                        _frontier_nnz_49464 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_49462 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_49463 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_to_sparse_49463, _frontier_use_dense_49462, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_959d6f671c4146c29f65f63bca5da7f9(remaining, _degree_49442, k, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, remaining_count, _frontier_alt_49459, _frontier_nnz_49464, _frontier_use_dense_49462, _frontier_to_sparse_49463, finch_size(remaining, 0), finch_size(_frontier_alt_49459, 0))
                        _degree_49442 = glam_release!(_degree_49442, glam_args)
                        _frontier_nnz_49464 = glam_release!(_frontier_nnz_49464, glam_args)
                        if _frontier_to_sparse_49463[]
                            _frontier_to_sparse_49463 = glam_release!(_frontier_to_sparse_49463, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_49459, 0), ))
                            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_use_dense_49462, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_d2bcbaeca75e4d63a5f9f33d867dcddb(_frontier_alt_49459, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_use_dense_49462, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_49459, 0))
                        else
                            _frontier_to_sparse_49463 = glam_release!(_frontier_to_sparse_49463, glam_args)
                        end
                    else
                        _frontier_in_dense_49461 = glam_release!(_frontier_in_dense_49461, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f723deb356164fc291cc7f53ab870358(remaining, _degree_49442, k, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, remaining_count, frontier, finch_size(remaining, 0))
                        _degree_49442 = glam_release!(_degree_49442, glam_args)
                        _frontier_stored_49465 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_49462 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_use_dense_49462, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_332c3b6b5ff948ebb41c038e1b03a0f1(_frontier_stored_49465, frontier, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_49462)
                        _frontier_stored_49465 = glam_release!(_frontier_stored_49465, glam_args)
                        if _frontier_use_dense_49462[]
                            _frontier_alt_49459 = glam_release!(_frontier_alt_49459, glam_args)
                            _frontier_alt_49459 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_use_dense_49462, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f238cc185e2d4f3691724186b9112d86(frontier, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_use_dense_49462, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_49459, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_49461 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_fdab91a875fd4a0cbfeb0328dca72df9(_frontier_use_dense_49462, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_49461)
                    _frontier_use_dense_49462 = glam_release!(_frontier_use_dense_49462, glam_args)
                else
                    _remaining_use_dense_49454 = glam_release!(_remaining_use_dense_49454, glam_args)
                    if _frontier_in_dense_49461[]
                        __remaining_alt_49451_stored_49491 = glam_dimension_size(_remaining_alt_49451, 0)
                        _push_pull_cost_49494 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_49495 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_49496 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _push_pull_condition_49496, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_cf34119888fd4f5e891d11c56b68b202(_G_T_49470, __remaining_alt_49451_stored_49491, _frontier_alt_49459, __G_T_49490_stored_49492, G, _G_stored_49473, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49497_stored_49500, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_49494, _push_pull_cost_49495, _push_pull_condition_49496)
                        __remaining_alt_49451_stored_49491 = glam_release!(__remaining_alt_49451_stored_49491, glam_args)
                        _push_pull_cost_49494 = glam_release!(_push_pull_cost_49494, glam_args)
                        _push_pull_cost_49495 = glam_release!(_push_pull_cost_49495, glam_args)
                        if _push_pull_condition_49496[]
                            _push_pull_condition_49496 = glam_release!(_push_pull_condition_49496, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_49470, 0), ))
                            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_8e6c98d1ad024a1f9db363ce1da16275(_frontier_alt_49459, _G_T_49470, _remaining_alt_49451, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_stored_49473, _frontier_in_dense_49461, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_49459, 0), finch_size(_G_T_49470, 0))
                        else
                            _push_pull_condition_49496 = glam_release!(_push_pull_condition_49496, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_287a856a02844b30a1649c7e64839996(_frontier_alt_49459, G, _remaining_alt_49451, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_in_dense_49461, _remaining_in_dense_49453, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_49459, 0), finch_size(G, 1))
                        end
                    else
                        __remaining_alt_49451_stored_49498 = glam_dimension_size(_remaining_alt_49451, 0)
                        _frontier_stored_49499 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_49502 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_49503 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_49504 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _push_pull_condition_49504, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_bf7ae3ad081f47fcaf04bedbd664774b(_G_T_49470, __remaining_alt_49451_stored_49498, _frontier_stored_49499, __G_T_49497_stored_49500, G, _G_stored_49473, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_49502, _push_pull_cost_49503, _push_pull_condition_49504)
                        __remaining_alt_49451_stored_49498 = glam_release!(__remaining_alt_49451_stored_49498, glam_args)
                        _frontier_stored_49499 = glam_release!(_frontier_stored_49499, glam_args)
                        _push_pull_cost_49502 = glam_release!(_push_pull_cost_49502, glam_args)
                        _push_pull_cost_49503 = glam_release!(_push_pull_cost_49503, glam_args)
                        if _push_pull_condition_49504[]
                            _push_pull_condition_49504 = glam_release!(_push_pull_condition_49504, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_49470, 0), ))
                            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_c612e10b8b5140e298ba176afa7a1823(frontier, _G_T_49470, _remaining_alt_49451, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_in_dense_49453, G, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_49470, 0))
                        else
                            _push_pull_condition_49504 = glam_release!(_push_pull_condition_49504, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_ddd0f21b2ba649aa8b8eb21a98fb681b(frontier, G, _remaining_alt_49451, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_in_dense_49453, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                        end
                    end
                    _degree_49442 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_remaining_alt_49451, 0), ))
                    (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _degree_49442, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_fc063ddbf4df475eb690770c6dc7ff3f(_remaining_alt_49451, degree, delta, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_in_dense_49453, G, decomp, frontier, k, remaining, remaining_count, _degree_49442, finch_size(_remaining_alt_49451, 0), finch_size(_degree_49442, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_49461[]
                        _frontier_in_dense_49461 = glam_release!(_frontier_in_dense_49461, glam_args)
                        _frontier_alt_49459 = glam_release!(_frontier_alt_49459, glam_args)
                        _frontier_alt_49459 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_49451, 0), ))
                        _frontier_nnz_49468 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_49466 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_49467 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_to_sparse_49467, _frontier_use_dense_49466, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c669fce6094543d3838c281f3c126fb3(_remaining_alt_49451, _degree_49442, k, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _remaining_in_dense_49453, G, decomp, degree, frontier, remaining, remaining_count, _frontier_alt_49459, _frontier_nnz_49468, _frontier_use_dense_49466, _frontier_to_sparse_49467, finch_size(_remaining_alt_49451, 0), finch_size(_frontier_alt_49459, 0))
                        _degree_49442 = glam_release!(_degree_49442, glam_args)
                        _frontier_nnz_49468 = glam_release!(_frontier_nnz_49468, glam_args)
                        if _frontier_to_sparse_49467[]
                            _frontier_to_sparse_49467 = glam_release!(_frontier_to_sparse_49467, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_49459, 0), ))
                            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_use_dense_49466, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_d2bcbaeca75e4d63a5f9f33d867dcddb(_frontier_alt_49459, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_use_dense_49466, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_49459, 0))
                        else
                            _frontier_to_sparse_49467 = glam_release!(_frontier_to_sparse_49467, glam_args)
                        end
                    else
                        _frontier_in_dense_49461 = glam_release!(_frontier_in_dense_49461, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_remaining_alt_49451, 0), ))
                        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_05f9060d12e8467ebf2bddd8dc9b8336(_remaining_alt_49451, _degree_49442, k, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _remaining_in_dense_49453, G, decomp, degree, remaining, remaining_count, frontier, finch_size(_remaining_alt_49451, 0))
                        _degree_49442 = glam_release!(_degree_49442, glam_args)
                        _frontier_stored_49469 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_49466 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_use_dense_49466, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_332c3b6b5ff948ebb41c038e1b03a0f1(_frontier_stored_49469, frontier, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_49466)
                        _frontier_stored_49469 = glam_release!(_frontier_stored_49469, glam_args)
                        if _frontier_use_dense_49466[]
                            _frontier_alt_49459 = glam_release!(_frontier_alt_49459, glam_args)
                            _frontier_alt_49459 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_use_dense_49466, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f238cc185e2d4f3691724186b9112d86(frontier, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_use_dense_49466, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_49459, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_49461 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_fdab91a875fd4a0cbfeb0328dca72df9(_frontier_use_dense_49466, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_49461)
                    _frontier_use_dense_49466 = glam_release!(_frontier_use_dense_49466, glam_args)
                end
                if _frontier_in_dense_49461[]
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_35e86313dd024bf280abe80afdac8a9d(_frontier_alt_49459, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, frontier_count, finch_size(_frontier_alt_49459, 0))
                else
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_4e6e35d517034948ad49969688a04642(frontier, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, k, remaining, remaining_count, frontier_count, finch_size(frontier, 0))
                end
                _condition_49450 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _condition_49450, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_d2ef68a3292a47f59cd8be68a7af485c(frontier_count, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_alt_49459, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_dense_49453, G, decomp, degree, frontier, k, remaining, remaining_count, _condition_49450)
            end
            _condition_49450 = glam_release!(_condition_49450, glam_args)
            break
        end
        _condition_49450 = glam_release!(_condition_49450, glam_args)
        _remaining_in_alt_49458 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_in_dense_49461, _remaining_alt_49451, _remaining_in_alt_49458, G, decomp, degree, k, remaining, remaining_count, ) = kernel_f1e07c0859e3407eb79ba9170a99d176(_remaining_in_dense_49453, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_in_dense_49461, _remaining_alt_49451, G, decomp, degree, k, remaining, remaining_count, _remaining_in_alt_49458)
        _frontier_alt_49459 = glam_release!(_frontier_alt_49459, glam_args)
        _remaining_in_dense_49453 = glam_release!(_remaining_in_dense_49453, glam_args)
        frontier = glam_release!(frontier, glam_args)
        frontier_count = glam_release!(frontier_count, glam_args)
        if _remaining_in_alt_49458[]
            _remaining_in_alt_49458 = glam_release!(_remaining_in_alt_49458, glam_args)
            remaining = glam_release!(remaining, glam_args)
            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_49451, 0), ))
            (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_in_dense_49461, G, decomp, degree, k, remaining, remaining_count, ) = kernel_9b4b8e1244bc4adaa2da0e45952d4bf2(_remaining_alt_49451, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _frontier_in_dense_49461, G, decomp, degree, k, remaining_count, remaining, finch_size(_remaining_alt_49451, 0))
            _remaining_alt_49451 = glam_release!(_remaining_alt_49451, glam_args)
        else
            _remaining_in_alt_49458 = glam_release!(_remaining_in_alt_49458, glam_args)
            _remaining_alt_49451 = glam_release!(_remaining_alt_49451, glam_args)
        end
        if _frontier_in_dense_49461[]
            _frontier_in_dense_49461 = glam_release!(_frontier_in_dense_49461, glam_args)
        else
            _frontier_in_dense_49461 = glam_release!(_frontier_in_dense_49461, glam_args)
        end
        _condition_49449 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, _condition_49449, G, decomp, degree, k, remaining, remaining_count, ) = kernel_b109547206234f5db4e21088855ddbc1(remaining_count, __G_T_49470_stored_49472, __G_T_49477_stored_49478, __G_T_49483_stored_49485, __G_T_49490_stored_49492, __G_T_49497_stored_49500, _G_T_49470, _G_stored_49473, G, decomp, degree, k, remaining, _condition_49449)
    end
    _condition_49449 = glam_release!(_condition_49449, glam_args)
    return (decomp, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = kcore_all(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
