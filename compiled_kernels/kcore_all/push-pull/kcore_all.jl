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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#38794 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#38794, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_125833d6e84042b39259c4d6c770e309(v0,v1)
        v1[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v0
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#38796 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#38796, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_05c3d9f294274d4eb10bcb0a99d3c42d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v11)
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
        v5[] <<Finch.initwrite(0)>>= 0
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v4[] > 0)
        return v6,v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 2
# arguments: k :: FiberTensorFType(ElementLevelFType(fv=0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#38797 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#38799 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #condition#38797, #init_arg#38799, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_4f2cfdb5bc5d4159aa24d9b7eda9271a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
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
        v16[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v4,v5,v6,v7,v8,v9,v10,v15,v16,v11,v3,v1,v13,v14,v0,v2,v12
    end
end)

# block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#38797 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#38807 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #condition#38797, #init_arg#38807, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_4606cf894c4046e39f6efea79f5580c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] <<Finch.initwrite(false)>>= true
        v18[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v18,v9,v17,v10,v11,v12,v0,v13,v14,v15,v16
    end
end)

# block kernel 4
# arguments: ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#38797 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #condition#38797, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_5f6e0158bb5648d3ae31289de0fa5aec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19[] <<Finch.initwrite(false)>>= false
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 5
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_count#38788 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_a14773389d6d4b0b843d80d46cc4eab2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v19[] <<Finch.initwrite(0)>>= (v0[] - v1[])
        for v30 = 1:v21
            v2[v30] &= !(v3[v30])
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v3,v18,v2,v19
    end
end)

# block kernel 6
# arguments: #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#38818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#38821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#38822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#38823 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #push_pull_condition#38823, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_26165492829e47678848480f81c6eb20(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v20[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v21[] <<Finch.initwrite(false)>>= (v19[] <= v20[])
        return v3,v6,v7,v8,v9,v0,v5,v10,v11,v21,v12,v13,v4,v14,v15,v16,v17,v1,v18
    end
end)

# block kernel 7
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, delta, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_a6861cf0e56b47eba5d1876316b9fb79(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, delta, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_540a9176777348c68f11faea8b04753e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#38789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#38797 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #condition#38797, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_d29d09de0ade4c8abd252ee75de81387(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v33)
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
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_count#38788 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_cb62ba794e2a4d4490dd88ab977277d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19[] <<Finch.initwrite(0)>>= (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 11
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#38803 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#38801 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#38802 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_to_sparse#38802, #remaining_use_dense#38801, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_d8f344b7cc8e4ea6906d2ea7f058c60d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v30 = 1:v21
            v0[v30] &= !(v1[v30])
        end
        v17 .= 0
        for v31 = 1:v20
            v17[] += !isequal(v0[v31],false)
        end
        v18[] <<Finch.initwrite(false)>>= (v17[] > (0.1 * finch_size(v0,0)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v10,v19,v18,v11,v12,v13,v14,v15,v0,v16
    end
end)

# block kernel 12
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#38801 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_use_dense#38801, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_cc87348ae6fa4e099ebf57277a32a012(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_8b2399e237024085b62aaec4394e3a1a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        for v27 = 1:v18
            v0[v27] &= !(v1[v27])
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 14
# arguments: #remaining_stored#38804 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#38801 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_use_dense#38801, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_a8078640095842988cbb50457641e1c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v18,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 15
# arguments: #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#38801 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_use_dense#38801, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_e80048c1c1014923a705f92e27820ab8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            v17[v28] <<Finch.initwrite(false)>>= v0[v28]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v17,v16
    end
end)

# block kernel 16
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#38803 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#38801 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#38802 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_to_sparse#38802, #remaining_use_dense#38801, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_15d383bc836746198dbe863786032647(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v30 = 1:v21
            v0[v30] &= !(v1[v30])
        end
        v17 .= 0
        for v31 = 1:v20
            v17[] += !isequal(v0[v31],false)
        end
        v18[] <<Finch.initwrite(false)>>= (v17[] > (0.1 * finch_size(v0,0)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v19,v18,v12,v13,v14,v1,v15,v0,v16
    end
end)

# block kernel 17
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#38801 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_use_dense#38801, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_cc87348ae6fa4e099ebf57277a32a012

# block kernel 18
# arguments: #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_55767afcfe124d0ba632af88a86e5bf3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        for v27 = 1:v18
            v0[v27] &= !(v1[v27])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v1,v14,v15,v16
    end
end)

# block kernel 19
# arguments: #remaining_stored#38804 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#38801 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_use_dense#38801, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_a8078640095842988cbb50457641e1c6

# block kernel 20
# arguments: #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#38801 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_use_dense#38801, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_e80048c1c1014923a705f92e27820ab8

# block kernel 21
# arguments: #remaining_use_dense#38801 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, #remaining_use_dense#38801, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_856d5c3ada804acfb8c736915c277954(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v18,v0,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 22
# arguments: #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#38827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#38828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#38829 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #push_pull_condition#38829, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_dedd88facc6e4be0ab216035b825fcc5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1))
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v6,v3,v7,v8,v9,v0,v5,v2,v10,v20,v11,v12,v4,v13,v14,v15,v16,v1,v17
    end
end)

# block kernel 23
# arguments: #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_22b933bcd5244bc0ae0e31642ecc0d54(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_bed61746ea7f4963a5860ec0f4e350dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#38831 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#38834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#38835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#38836 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #push_pull_condition#38836, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_94a98fe7bd20439e9d6532415eedde29(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v20[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v21[] <<Finch.initwrite(false)>>= (v19[] <= v20[])
        return v6,v7,v3,v8,v9,v0,v5,v10,v11,v21,v12,v13,v4,v14,v15,v16,v17,v1,v18
    end
end)

# block kernel 26
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_f92275bc4e8a498ba64145cfd7d0241a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_16c0acfac61c4746a6050dabb12256d3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#38789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #degree#38789, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_83e81cc46b9a40ddab17ab1554f52655(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#38789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#38811 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#38809 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#38810 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_to_sparse#38810, #frontier_use_dense#38809, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_1a582126d4ef4f8d9ea8b0453540b364(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v31)
        v17 .= false
        for v32 = 1:v21
            v17[v32] <<Finch.initwrite(false)>>= Finch.and(v0[v32],(v1[v32] <= v2[]))
        end
        v18 .= 0
        for v33 = 1:v31
            v18[] += !isequal(v17[v33],false)
        end
        v19[] <<Finch.initwrite(false)>>= (v18[] > (0.1 * finch_size(v17,0)))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v3,v4,v5,v6,v7,v8,v9,v17,v20,v19,v10,v11,v12,v13,v14,v15,v2,v0,v16
    end
end)

# block kernel 30
# arguments: #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#38809 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_use_dense#38809, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_7a9deded98114064b95c6442974eb3b6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#38789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_047940b6325642fabe8df569489b4647(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #frontier_stored#38812 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#38809 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_use_dense#38809, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_50cc9e258b874691b5b3ea0b59fa7a82(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v18,v10,v11,v12,v13,v14,v1,v15,v16,v17
    end
end)

# block kernel 33
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#38809 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_use_dense#38809, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_d07a584153554944b1dd0877f2c84639(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            v17[v28] <<Finch.initwrite(false)>>= v0[v28]
        end
        return v1,v2,v3,v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16
    end
end)

# block kernel 34
# arguments: #frontier_use_dense#38809 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_6af4e1d3d01f4ceda82ecebbb986116e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v18,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 35
# arguments: #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##remaining_alt#38798_stored#38838 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#38841 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#38842 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#38843 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #push_pull_condition#38843, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_fb5b44406a9b420e9d31b992df664e04(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),v1[]),1) * max(min(finch_size(v2,0),v3[]),1))
        v20[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v21[] <<Finch.initwrite(false)>>= (v19[] <= v20[])
        return v6,v7,v8,v3,v9,v0,v5,v2,v10,v21,v11,v12,v4,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 36
# arguments: #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_b993eddeb91c4692b68bc5970bd770e9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_0d35d01a541c4bdea4b02a888f74dd2e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##remaining_alt#38798_stored#38845 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#38846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#38849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#38850 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#38851 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #push_pull_condition#38851, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_01a73f84e9484c99ba15b3c8a501b7fd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),v1[]),1) * max(min(v2[],v3[]),1))
        v21[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v22[] <<Finch.initwrite(false)>>= (v20[] <= v21[])
        return v6,v7,v8,v9,v3,v0,v5,v10,v11,v22,v12,v13,v4,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 39
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_19abce4e69404edf975eb5000619238c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_9f4e62ea8b8b48e18e0948e402d83ba0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#38789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #degree#38789, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_d2e505a446694f3aa3e908cd284885f3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31)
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
# arguments: #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#38789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#38815 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#38813 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#38814 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_to_sparse#38814, #frontier_use_dense#38813, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_dc35f5b364654d90adbe3b4d6c57223b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v31)
        v17 .= false
        for v32 = 1:v21
            v17[v32] <<Finch.initwrite(false)>>= Finch.and(v0[v32],(v1[v32] <= v2[]))
        end
        v18 .= 0
        for v33 = 1:v31
            v18[] += !isequal(v17[v33],false)
        end
        v19[] <<Finch.initwrite(false)>>= (v18[] > (0.1 * finch_size(v17,0)))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v3,v4,v5,v6,v7,v8,v9,v17,v20,v19,v0,v10,v11,v12,v13,v14,v2,v15,v16
    end
end)

# block kernel 43
# arguments: #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#38813 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_use_dense#38813, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_7a9deded98114064b95c6442974eb3b6

# block kernel 44
# arguments: #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#38789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_6e076304359f4b91937ba86a595a8099(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #frontier_stored#38816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#38813 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_use_dense#38813, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_50cc9e258b874691b5b3ea0b59fa7a82

# block kernel 46
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#38813 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_use_dense#38813, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_d07a584153554944b1dd0877f2c84639

# block kernel 47
# arguments: #frontier_use_dense#38813 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_6af4e1d3d01f4ceda82ecebbb986116e

# block kernel 48
# arguments: #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_3a61e29801a9485b8a4ea007129ff9cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        for v29 = 1:v19
            v18[] += v0[v29]
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v18,v15,v16,v17
    end
end)

# block kernel 49
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_8c5f7be8cbd94b7f8613115bc3be7e81(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        for v29 = 1:v19
            v18[] += v0[v29]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v18,v15,v16,v17
    end
end)

# block kernel 50
# arguments: frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#38806 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#38797 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #condition#38797, #frontier_alt#38806, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_dense#38800, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_71e85e822d4947b19a4726ff7da27140(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v4,v5,v6,v7,v19,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18
    end
end)

# block kernel 51
# arguments: #remaining_in_dense#38800 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_alt#38805 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_in_dense#38808, #remaining_alt#38798, #remaining_in_alt#38805, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_a7f4efd5e19b44879e1d4b1f19ca4070(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 52
# arguments: #remaining_alt#38798 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#38808 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #frontier_in_dense#38808, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_83590480edd5441593cb5685e80197b1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v23 = 1:v15
            v14[v23] <<Finch.initwrite(false)>>= v0[v23]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v13
    end
end)

# block kernel 53
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#38817_stored#38819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38824_stored#38825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38830_stored#38832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38837_stored#38839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#38844_stored#38847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#38817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#38820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#38796 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#38817_stored#38819, ##G_T#38824_stored#38825, ##G_T#38830_stored#38832, ##G_T#38837_stored#38839, ##G_T#38844_stored#38847, #G_T#38817, #G_stored#38820, #condition#38796, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_9b73600b508a4e4f986974c1b029e346(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v4,v5,v6,v7,v13,v8,v9,v10,v11,v12,v0
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Vector{Int64}(undef, d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))

function kcore_all(G)
    local _init_arg_38794, decomp, degree, remaining, remaining_count, k, _condition_38796, _G_T_38817, _G_stored_38820, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, frontier, frontier_count, _condition_38797, _init_arg_38799, _remaining_alt_38798, _remaining_in_dense_38800, _init_arg_38807, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_count_38788, _frontier_stored_38818, _push_pull_cost_38821, _push_pull_cost_38822, _push_pull_condition_38823, delta, _degree_38789, _remaining_nnz_38803, _remaining_use_dense_38801, _remaining_to_sparse_38802, _remaining_stored_38804, _push_pull_cost_38827, _push_pull_cost_38828, _push_pull_condition_38829, _frontier_stored_38831, _push_pull_cost_38834, _push_pull_cost_38835, _push_pull_condition_38836, _frontier_nnz_38811, _frontier_use_dense_38809, _frontier_to_sparse_38810, _frontier_stored_38812, __remaining_alt_38798_stored_38838, _push_pull_cost_38841, _push_pull_cost_38842, _push_pull_condition_38843, __remaining_alt_38798_stored_38845, _frontier_stored_38846, _push_pull_cost_38849, _push_pull_cost_38850, _push_pull_condition_38851, _frontier_nnz_38815, _frontier_use_dense_38813, _frontier_to_sparse_38814, _frontier_stored_38816, _remaining_in_alt_38805
    glam_args = (G, )
    _init_arg_38794 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_38794, G, ) = kernel_125833d6e84042b39259c4d6c770e309(G, _init_arg_38794)
    decomp = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_38794[]))), Int(_init_arg_38794[])))
    _init_arg_38794 = glam_release!(_init_arg_38794, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    k = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_38796 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_38796, G, decomp, degree, k, remaining, remaining_count, ) = kernel_05c3d9f294274d4eb10bcb0a99d3c42d(G, decomp, degree, remaining, remaining_count, k, _condition_38796, finch_size(G, 0), finch_size(G, 1), finch_size(degree, 0), finch_size(remaining, 0))
    _G_T_38817 = glam_transpose(G, (1, 0,))
    _G_stored_38820 = glam_dimension_size(G, 1)
    __G_T_38817_stored_38819 = glam_dimension_size(_G_T_38817, 1)
    __G_T_38824_stored_38825 = glam_dimension_size(_G_T_38817, 1)
    __G_T_38830_stored_38832 = glam_dimension_size(_G_T_38817, 1)
    __G_T_38837_stored_38839 = glam_dimension_size(_G_T_38817, 1)
    __G_T_38844_stored_38847 = glam_dimension_size(_G_T_38817, 1)
    while _condition_38796[]
        _condition_38796 = glam_release!(_condition_38796, glam_args)
        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(degree, 0), ))
        frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_38797 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_38799 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _condition_38797, _init_arg_38799, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_4f2cfdb5bc5d4159aa24d9b7eda9271a(k, degree, remaining, decomp, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, G, remaining_count, frontier, frontier_count, _condition_38797, _init_arg_38799, finch_size(degree, 0), finch_size(remaining, 0), finch_size(frontier, 0))
        _remaining_alt_38798 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_38799[]))), Int(_init_arg_38799[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_38799[])), Finch.PlusOneVector(Int64[])))
        _init_arg_38799 = glam_release!(_init_arg_38799, glam_args)
        _remaining_in_dense_38800 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_38807 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _condition_38797, _init_arg_38807, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_4606cf894c4046e39f6efea79f5580c8(frontier, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _condition_38797, _remaining_alt_38798, G, decomp, degree, frontier_count, k, remaining, remaining_count, _remaining_in_dense_38800, _init_arg_38807)
        _frontier_alt_38806 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_38807[]))), Int(_init_arg_38807[])))
        _init_arg_38807 = glam_release!(_init_arg_38807, glam_args)
        _frontier_in_dense_38808 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _condition_38797, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_5f6e0158bb5648d3ae31289de0fa5aec(__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _condition_38797, _frontier_alt_38806, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, _frontier_in_dense_38808)
        while _condition_38797[]
            _condition_38797 = glam_release!(_condition_38797, glam_args)
            _remaining_count_38788 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            glam_release!(remaining_count, glam_args)
            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a14773389d6d4b0b843d80d46cc4eab2(remaining_count, frontier_count, remaining, frontier, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, k, _remaining_count_38788, finch_size(frontier, 0))
            frontier_count = glam_release!(frontier_count, glam_args)
            _frontier_stored_38818 = glam_dimension_size(frontier, 0)
            _push_pull_cost_38821 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _push_pull_cost_38822 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _push_pull_condition_38823 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _push_pull_condition_38823, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_26165492829e47678848480f81c6eb20(_G_T_38817, remaining, _frontier_stored_38818, __G_T_38817_stored_38819, G, _G_stored_38820, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, decomp, degree, frontier, k, remaining_count, _push_pull_cost_38821, _push_pull_cost_38822, _push_pull_condition_38823)
            _frontier_stored_38818 = glam_release!(_frontier_stored_38818, glam_args)
            _push_pull_cost_38821 = glam_release!(_push_pull_cost_38821, glam_args)
            _push_pull_cost_38822 = glam_release!(_push_pull_cost_38822, glam_args)
            if _push_pull_condition_38823[]
                _push_pull_condition_38823 = glam_release!(_push_pull_condition_38823, glam_args)
                delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_38817, 0), ))
                (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, delta, k, remaining, remaining_count, ) = kernel_a6861cf0e56b47eba5d1876316b9fb79(frontier, _G_T_38817, remaining, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_38817, 0))
                frontier = glam_release!(frontier, glam_args)
            else
                _push_pull_condition_38823 = glam_release!(_push_pull_condition_38823, glam_args)
                delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, delta, k, remaining, remaining_count, ) = kernel_540a9176777348c68f11faea8b04753e(frontier, G, remaining, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                frontier = glam_release!(frontier, glam_args)
            end
            _degree_38789 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
            frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_38797 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(degree, glam_args)
            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _condition_38797, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_d29d09de0ade4c8abd252ee75de81387(remaining, degree, delta, k, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, remaining_count, _degree_38789, frontier, frontier_count, _condition_38797, finch_size(remaining, 0), finch_size(frontier, 0))
            delta = glam_release!(delta, glam_args)
            while _condition_38797[]
                _condition_38797 = glam_release!(_condition_38797, glam_args)
                _remaining_count_38788 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                glam_release!(remaining_count, glam_args)
                (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_cb62ba794e2a4d4490dd88ab977277d0(remaining_count, frontier_count, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, _remaining_count_38788)
                frontier_count = glam_release!(frontier_count, glam_args)
                if _frontier_in_dense_38808[]
                    if _remaining_in_dense_38800[]
                        _remaining_in_dense_38800 = glam_release!(_remaining_in_dense_38800, glam_args)
                        _remaining_nnz_38803 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_38801 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_38802 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_to_sparse_38802, _remaining_use_dense_38801, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_d8f344b7cc8e4ea6906d2ea7f058c60d(remaining, _frontier_alt_38806, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_in_dense_38808, _remaining_alt_38798, G, decomp, degree, frontier, k, remaining_count, _remaining_nnz_38803, _remaining_use_dense_38801, _remaining_to_sparse_38802, finch_size(remaining, 0), finch_size(_frontier_alt_38806, 0))
                        _remaining_nnz_38803 = glam_release!(_remaining_nnz_38803, glam_args)
                        if _remaining_to_sparse_38802[]
                            _remaining_to_sparse_38802 = glam_release!(_remaining_to_sparse_38802, glam_args)
                            _remaining_alt_38798 = glam_release!(_remaining_alt_38798, glam_args)
                            _remaining_alt_38798 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_use_dense_38801, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_cc87348ae6fa4e099ebf57277a32a012(remaining, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_use_dense_38801, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_38798, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_38802 = glam_release!(_remaining_to_sparse_38802, glam_args)
                        end
                    else
                        _remaining_in_dense_38800 = glam_release!(_remaining_in_dense_38800, glam_args)
                        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8b2399e237024085b62aaec4394e3a1a(_remaining_alt_38798, _frontier_alt_38806, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_in_dense_38808, G, decomp, degree, frontier, k, remaining, remaining_count, finch_size(_frontier_alt_38806, 0))
                        _remaining_stored_38804 = glam_dimension_size(_remaining_alt_38798, 0)
                        _remaining_use_dense_38801 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_use_dense_38801, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a8078640095842988cbb50457641e1c6(_remaining_stored_38804, _remaining_alt_38798, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_38801)
                        _remaining_stored_38804 = glam_release!(_remaining_stored_38804, glam_args)
                        if _remaining_use_dense_38801[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_38798, 0), ))
                            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_use_dense_38801, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e80048c1c1014923a705f92e27820ab8(_remaining_alt_38798, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_use_dense_38801, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_38798, 0))
                        end
                    end
                else
                    if _remaining_in_dense_38800[]
                        _remaining_in_dense_38800 = glam_release!(_remaining_in_dense_38800, glam_args)
                        _remaining_nnz_38803 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_38801 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_38802 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_to_sparse_38802, _remaining_use_dense_38801, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_15d383bc836746198dbe863786032647(remaining, frontier, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, G, decomp, degree, k, remaining_count, _remaining_nnz_38803, _remaining_use_dense_38801, _remaining_to_sparse_38802, finch_size(remaining, 0), finch_size(frontier, 0))
                        _remaining_nnz_38803 = glam_release!(_remaining_nnz_38803, glam_args)
                        if _remaining_to_sparse_38802[]
                            _remaining_to_sparse_38802 = glam_release!(_remaining_to_sparse_38802, glam_args)
                            _remaining_alt_38798 = glam_release!(_remaining_alt_38798, glam_args)
                            _remaining_alt_38798 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_use_dense_38801, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_cc87348ae6fa4e099ebf57277a32a012(remaining, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_use_dense_38801, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_38798, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_38802 = glam_release!(_remaining_to_sparse_38802, glam_args)
                        end
                    else
                        _remaining_in_dense_38800 = glam_release!(_remaining_in_dense_38800, glam_args)
                        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_55767afcfe124d0ba632af88a86e5bf3(_remaining_alt_38798, frontier, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, G, decomp, degree, k, remaining, remaining_count, finch_size(frontier, 0))
                        _remaining_stored_38804 = glam_dimension_size(_remaining_alt_38798, 0)
                        _remaining_use_dense_38801 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_use_dense_38801, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a8078640095842988cbb50457641e1c6(_remaining_stored_38804, _remaining_alt_38798, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_38801)
                        _remaining_stored_38804 = glam_release!(_remaining_stored_38804, glam_args)
                        if _remaining_use_dense_38801[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_38798, 0), ))
                            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_use_dense_38801, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e80048c1c1014923a705f92e27820ab8(_remaining_alt_38798, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_use_dense_38801, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_38798, 0))
                        end
                    end
                end
                _remaining_in_dense_38800 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, _remaining_use_dense_38801, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_856d5c3ada804acfb8c736915c277954(_remaining_use_dense_38801, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_38800)
                if _remaining_use_dense_38801[]
                    _remaining_use_dense_38801 = glam_release!(_remaining_use_dense_38801, glam_args)
                    if _frontier_in_dense_38808[]
                        _push_pull_cost_38827 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_38828 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_38829 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _push_pull_condition_38829, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_dedd88facc6e4be0ab216035b825fcc5(_G_T_38817, remaining, _frontier_alt_38806, __G_T_38824_stored_38825, G, _G_stored_38820, __G_T_38817_stored_38819, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, decomp, degree, frontier, k, remaining_count, _push_pull_cost_38827, _push_pull_cost_38828, _push_pull_condition_38829)
                        _push_pull_cost_38827 = glam_release!(_push_pull_cost_38827, glam_args)
                        _push_pull_cost_38828 = glam_release!(_push_pull_cost_38828, glam_args)
                        if _push_pull_condition_38829[]
                            _push_pull_condition_38829 = glam_release!(_push_pull_condition_38829, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_38817, 0), ))
                            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_22b933bcd5244bc0ae0e31642ecc0d54(_frontier_alt_38806, _G_T_38817, remaining, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_stored_38820, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_38806, 0), finch_size(_G_T_38817, 0))
                        else
                            _push_pull_condition_38829 = glam_release!(_push_pull_condition_38829, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_bed61746ea7f4963a5860ec0f4e350dc(_frontier_alt_38806, G, remaining, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_38806, 0), finch_size(G, 1))
                        end
                    else
                        _frontier_stored_38831 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_38834 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_38835 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_38836 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _push_pull_condition_38836, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_94a98fe7bd20439e9d6532415eedde29(_G_T_38817, remaining, _frontier_stored_38831, __G_T_38830_stored_38832, G, _G_stored_38820, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, decomp, degree, frontier, k, remaining_count, _push_pull_cost_38834, _push_pull_cost_38835, _push_pull_condition_38836)
                        _frontier_stored_38831 = glam_release!(_frontier_stored_38831, glam_args)
                        _push_pull_cost_38834 = glam_release!(_push_pull_cost_38834, glam_args)
                        _push_pull_cost_38835 = glam_release!(_push_pull_cost_38835, glam_args)
                        if _push_pull_condition_38836[]
                            _push_pull_condition_38836 = glam_release!(_push_pull_condition_38836, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_38817, 0), ))
                            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_f92275bc4e8a498ba64145cfd7d0241a(frontier, _G_T_38817, remaining, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_38817, 0))
                        else
                            _push_pull_condition_38836 = glam_release!(_push_pull_condition_38836, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_16c0acfac61c4746a6050dabb12256d3(frontier, G, remaining, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                        end
                    end
                    _degree_38789 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
                    (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _degree_38789, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_83e81cc46b9a40ddab17ab1554f52655(remaining, degree, delta, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, frontier, k, remaining_count, _degree_38789, finch_size(remaining, 0), finch_size(_degree_38789, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_38808[]
                        _frontier_in_dense_38808 = glam_release!(_frontier_in_dense_38808, glam_args)
                        _frontier_alt_38806 = glam_release!(_frontier_alt_38806, glam_args)
                        _frontier_alt_38806 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(remaining, 0), ))
                        _frontier_nnz_38811 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_38809 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_38810 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_to_sparse_38810, _frontier_use_dense_38809, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1a582126d4ef4f8d9ea8b0453540b364(remaining, _degree_38789, k, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, remaining_count, _frontier_alt_38806, _frontier_nnz_38811, _frontier_use_dense_38809, _frontier_to_sparse_38810, finch_size(remaining, 0), finch_size(_frontier_alt_38806, 0))
                        _degree_38789 = glam_release!(_degree_38789, glam_args)
                        _frontier_nnz_38811 = glam_release!(_frontier_nnz_38811, glam_args)
                        if _frontier_to_sparse_38810[]
                            _frontier_to_sparse_38810 = glam_release!(_frontier_to_sparse_38810, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_38806, 0), ))
                            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_use_dense_38809, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_7a9deded98114064b95c6442974eb3b6(_frontier_alt_38806, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_use_dense_38809, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_38806, 0))
                        else
                            _frontier_to_sparse_38810 = glam_release!(_frontier_to_sparse_38810, glam_args)
                        end
                    else
                        _frontier_in_dense_38808 = glam_release!(_frontier_in_dense_38808, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_047940b6325642fabe8df569489b4647(remaining, _degree_38789, k, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, remaining_count, frontier, finch_size(remaining, 0))
                        _degree_38789 = glam_release!(_degree_38789, glam_args)
                        _frontier_stored_38812 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_38809 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_use_dense_38809, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_50cc9e258b874691b5b3ea0b59fa7a82(_frontier_stored_38812, frontier, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_38809)
                        _frontier_stored_38812 = glam_release!(_frontier_stored_38812, glam_args)
                        if _frontier_use_dense_38809[]
                            _frontier_alt_38806 = glam_release!(_frontier_alt_38806, glam_args)
                            _frontier_alt_38806 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_use_dense_38809, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_d07a584153554944b1dd0877f2c84639(frontier, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_use_dense_38809, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_38806, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_38808 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_6af4e1d3d01f4ceda82ecebbb986116e(_frontier_use_dense_38809, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_38808)
                    _frontier_use_dense_38809 = glam_release!(_frontier_use_dense_38809, glam_args)
                else
                    _remaining_use_dense_38801 = glam_release!(_remaining_use_dense_38801, glam_args)
                    if _frontier_in_dense_38808[]
                        __remaining_alt_38798_stored_38838 = glam_dimension_size(_remaining_alt_38798, 0)
                        _push_pull_cost_38841 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_38842 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_38843 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _push_pull_condition_38843, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_fb5b44406a9b420e9d31b992df664e04(_G_T_38817, __remaining_alt_38798_stored_38838, _frontier_alt_38806, __G_T_38837_stored_38839, G, _G_stored_38820, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38844_stored_38847, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_38841, _push_pull_cost_38842, _push_pull_condition_38843)
                        __remaining_alt_38798_stored_38838 = glam_release!(__remaining_alt_38798_stored_38838, glam_args)
                        _push_pull_cost_38841 = glam_release!(_push_pull_cost_38841, glam_args)
                        _push_pull_cost_38842 = glam_release!(_push_pull_cost_38842, glam_args)
                        if _push_pull_condition_38843[]
                            _push_pull_condition_38843 = glam_release!(_push_pull_condition_38843, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_38817, 0), ))
                            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_b993eddeb91c4692b68bc5970bd770e9(_frontier_alt_38806, _G_T_38817, _remaining_alt_38798, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_stored_38820, _frontier_in_dense_38808, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_38806, 0), finch_size(_G_T_38817, 0))
                        else
                            _push_pull_condition_38843 = glam_release!(_push_pull_condition_38843, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_0d35d01a541c4bdea4b02a888f74dd2e(_frontier_alt_38806, G, _remaining_alt_38798, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_in_dense_38808, _remaining_in_dense_38800, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_38806, 0), finch_size(G, 1))
                        end
                    else
                        __remaining_alt_38798_stored_38845 = glam_dimension_size(_remaining_alt_38798, 0)
                        _frontier_stored_38846 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_38849 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_38850 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_38851 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _push_pull_condition_38851, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_01a73f84e9484c99ba15b3c8a501b7fd(_G_T_38817, __remaining_alt_38798_stored_38845, _frontier_stored_38846, __G_T_38844_stored_38847, G, _G_stored_38820, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_38849, _push_pull_cost_38850, _push_pull_condition_38851)
                        __remaining_alt_38798_stored_38845 = glam_release!(__remaining_alt_38798_stored_38845, glam_args)
                        _frontier_stored_38846 = glam_release!(_frontier_stored_38846, glam_args)
                        _push_pull_cost_38849 = glam_release!(_push_pull_cost_38849, glam_args)
                        _push_pull_cost_38850 = glam_release!(_push_pull_cost_38850, glam_args)
                        if _push_pull_condition_38851[]
                            _push_pull_condition_38851 = glam_release!(_push_pull_condition_38851, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_38817, 0), ))
                            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_19abce4e69404edf975eb5000619238c(frontier, _G_T_38817, _remaining_alt_38798, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_in_dense_38800, G, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_38817, 0))
                        else
                            _push_pull_condition_38851 = glam_release!(_push_pull_condition_38851, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_9f4e62ea8b8b48e18e0948e402d83ba0(frontier, G, _remaining_alt_38798, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_in_dense_38800, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                        end
                    end
                    _degree_38789 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_remaining_alt_38798, 0), ))
                    (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _degree_38789, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_d2e505a446694f3aa3e908cd284885f3(_remaining_alt_38798, degree, delta, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_in_dense_38800, G, decomp, frontier, k, remaining, remaining_count, _degree_38789, finch_size(_remaining_alt_38798, 0), finch_size(_degree_38789, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_38808[]
                        _frontier_in_dense_38808 = glam_release!(_frontier_in_dense_38808, glam_args)
                        _frontier_alt_38806 = glam_release!(_frontier_alt_38806, glam_args)
                        _frontier_alt_38806 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_38798, 0), ))
                        _frontier_nnz_38815 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_38813 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_38814 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_to_sparse_38814, _frontier_use_dense_38813, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_dc35f5b364654d90adbe3b4d6c57223b(_remaining_alt_38798, _degree_38789, k, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _remaining_in_dense_38800, G, decomp, degree, frontier, remaining, remaining_count, _frontier_alt_38806, _frontier_nnz_38815, _frontier_use_dense_38813, _frontier_to_sparse_38814, finch_size(_remaining_alt_38798, 0), finch_size(_frontier_alt_38806, 0))
                        _degree_38789 = glam_release!(_degree_38789, glam_args)
                        _frontier_nnz_38815 = glam_release!(_frontier_nnz_38815, glam_args)
                        if _frontier_to_sparse_38814[]
                            _frontier_to_sparse_38814 = glam_release!(_frontier_to_sparse_38814, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_38806, 0), ))
                            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_use_dense_38813, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_7a9deded98114064b95c6442974eb3b6(_frontier_alt_38806, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_use_dense_38813, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_38806, 0))
                        else
                            _frontier_to_sparse_38814 = glam_release!(_frontier_to_sparse_38814, glam_args)
                        end
                    else
                        _frontier_in_dense_38808 = glam_release!(_frontier_in_dense_38808, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_remaining_alt_38798, 0), ))
                        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_6e076304359f4b91937ba86a595a8099(_remaining_alt_38798, _degree_38789, k, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _remaining_in_dense_38800, G, decomp, degree, remaining, remaining_count, frontier, finch_size(_remaining_alt_38798, 0))
                        _degree_38789 = glam_release!(_degree_38789, glam_args)
                        _frontier_stored_38816 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_38813 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_use_dense_38813, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_50cc9e258b874691b5b3ea0b59fa7a82(_frontier_stored_38816, frontier, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_38813)
                        _frontier_stored_38816 = glam_release!(_frontier_stored_38816, glam_args)
                        if _frontier_use_dense_38813[]
                            _frontier_alt_38806 = glam_release!(_frontier_alt_38806, glam_args)
                            _frontier_alt_38806 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_use_dense_38813, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_d07a584153554944b1dd0877f2c84639(frontier, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_use_dense_38813, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_38806, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_38808 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_6af4e1d3d01f4ceda82ecebbb986116e(_frontier_use_dense_38813, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_38808)
                    _frontier_use_dense_38813 = glam_release!(_frontier_use_dense_38813, glam_args)
                end
                if _frontier_in_dense_38808[]
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_3a61e29801a9485b8a4ea007129ff9cf(_frontier_alt_38806, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, frontier_count, finch_size(_frontier_alt_38806, 0))
                else
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_8c5f7be8cbd94b7f8613115bc3be7e81(frontier, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, k, remaining, remaining_count, frontier_count, finch_size(frontier, 0))
                end
                _condition_38797 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _condition_38797, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_71e85e822d4947b19a4726ff7da27140(frontier_count, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_alt_38806, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_dense_38800, G, decomp, degree, frontier, k, remaining, remaining_count, _condition_38797)
            end
            _condition_38797 = glam_release!(_condition_38797, glam_args)
            break
        end
        _condition_38797 = glam_release!(_condition_38797, glam_args)
        _remaining_in_alt_38805 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_in_dense_38808, _remaining_alt_38798, _remaining_in_alt_38805, G, decomp, degree, k, remaining, remaining_count, ) = kernel_a7f4efd5e19b44879e1d4b1f19ca4070(_remaining_in_dense_38800, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_in_dense_38808, _remaining_alt_38798, G, decomp, degree, k, remaining, remaining_count, _remaining_in_alt_38805)
        _frontier_alt_38806 = glam_release!(_frontier_alt_38806, glam_args)
        _remaining_in_dense_38800 = glam_release!(_remaining_in_dense_38800, glam_args)
        frontier = glam_release!(frontier, glam_args)
        frontier_count = glam_release!(frontier_count, glam_args)
        if _remaining_in_alt_38805[]
            _remaining_in_alt_38805 = glam_release!(_remaining_in_alt_38805, glam_args)
            remaining = glam_release!(remaining, glam_args)
            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_38798, 0), ))
            (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_in_dense_38808, G, decomp, degree, k, remaining, remaining_count, ) = kernel_83590480edd5441593cb5685e80197b1(_remaining_alt_38798, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _frontier_in_dense_38808, G, decomp, degree, k, remaining_count, remaining, finch_size(_remaining_alt_38798, 0))
            _remaining_alt_38798 = glam_release!(_remaining_alt_38798, glam_args)
        else
            _remaining_in_alt_38805 = glam_release!(_remaining_in_alt_38805, glam_args)
            _remaining_alt_38798 = glam_release!(_remaining_alt_38798, glam_args)
        end
        if _frontier_in_dense_38808[]
            _frontier_in_dense_38808 = glam_release!(_frontier_in_dense_38808, glam_args)
        else
            _frontier_in_dense_38808 = glam_release!(_frontier_in_dense_38808, glam_args)
        end
        _condition_38796 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, _condition_38796, G, decomp, degree, k, remaining, remaining_count, ) = kernel_9b73600b508a4e4f986974c1b029e346(remaining_count, __G_T_38817_stored_38819, __G_T_38824_stored_38825, __G_T_38830_stored_38832, __G_T_38837_stored_38839, __G_T_38844_stored_38847, _G_T_38817, _G_stored_38820, G, decomp, degree, k, remaining, _condition_38796)
    end
    _condition_38796 = glam_release!(_condition_38796, glam_args)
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
