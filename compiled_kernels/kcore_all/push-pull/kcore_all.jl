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

# Out-degrees the GLAM backend computes outside of Finch kernels.

# The number of entries row i of the matrix A stores, for each row i, as a
# Dense Float64 vector with fill 0.0. A is Dense over its rows (Python axis
# 0), and its rows are the inner level. A sparse row level reads only its ptr
# vector, so this never walks the edges. It counts the stored entries, so it
# equals the sum of A over each row only when A stores no explicit fills.
function glam_outdegree(A)
    rows = A.lvl
    n = rows.shape
    deg = Vector{Float64}(undef, n)
    glam_row_lengths!(deg, rows.lvl)
    return Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, deg), n))
end

glam_row_lengths!(deg, lvl::Finch.DenseLevel) = fill!(deg, lvl.shape)

function glam_row_lengths!(
    deg, lvl::Union{Finch.SparseListLevel, Finch.SparseByteMapLevel},
)
    ptr = lvl.ptr
    @inbounds for i in eachindex(deg)
        deg[i] = ptr[i + 1] - ptr[i]
    end
    return deg
end

# block kernel 0
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#25765 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#25765, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_ce940966c64b46d0971b5ec208708e6a(v0,v1)
        v1[] := finch_size(v0,0)
        return v1,v0
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#25767 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#25767, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_464969591185417086244c8531051184(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v11)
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
        v5[] := 0
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v4[] > 0)
        return v6,v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 2
# arguments: k :: FiberTensorFType(ElementLevelFType(fv=0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#25768 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#25770 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #condition#25768, #init_arg#25770, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_2259d99c79624e6ba26e8f05aaacca8a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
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
        v16[] := finch_size(v2,0)
        return v4,v5,v6,v7,v8,v9,v10,v15,v16,v11,v3,v1,v13,v14,v0,v2,v12
    end
end)

# block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#25768 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#25778 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #condition#25768, #init_arg#25778, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_8b5468c74c5d43daa72476f23f5ebd54(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := true
        v18[] := finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v18,v9,v17,v10,v11,v12,v0,v13,v14,v15,v16
    end
end)

# block kernel 4
# arguments: ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#25768 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #condition#25768, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_3fe98d6c763e4bba8e0e2a7f576dc2be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19[] := false
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 5
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_count#25759 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_763c225dfcc645e3900d1553dae4392f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v19[] := (v0[] - v1[])
        for v30 = 1:v21
            v2[v30] &= !(v3[v30])
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v3,v18,v2,v19
    end
end)

# block kernel 6
# arguments: #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#25789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#25792 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#25793 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#25794 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #push_pull_condition#25794, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_dbb8b3cd66b6492482d9b376c0176683(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v20[] := (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v21[] := (v19[] <= v20[])
        return v3,v6,v7,v8,v9,v0,v5,v10,v11,v21,v12,v13,v4,v14,v15,v16,v17,v1,v18
    end
end)

# block kernel 7
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, delta, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_3e76debf6264452b978b4661bbc72860(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, delta, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_465b9c5395b444aba580b5d2f753e0a8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#25768 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #condition#25768, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_6f4e56832eb448b9b29594557cec65e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v33)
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
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_count#25759 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_754cf47c1579442a8e777e5f3d7d0f77(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19[] := (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 11
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#25774 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#25772 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#25773 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_to_sparse#25773, #remaining_use_dense#25772, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_a5c3f7629ea34bf886ac74296c80c720(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v30 = 1:v21
            v0[v30] &= !(v1[v30])
        end
        v17 .= 0
        for v31 = 1:v20
            v17[] += !isequal(v0[v31],false)
        end
        v18[] := (v17[] > (0.1 * finch_size(v0,0)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v10,v19,v18,v11,v12,v13,v14,v15,v0,v16
    end
end)

# block kernel 12
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#25772 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_use_dense#25772, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_7e5eb6fad81e43ccb4e072ec0eceed3c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_3e1c1d79228e4526be92ea099bd9aac2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        for v27 = 1:v18
            v0[v27] &= !(v1[v27])
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 14
# arguments: #remaining_stored#25775 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#25772 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_use_dense#25772, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_5247fa5bfa4644c79231692a0a48489c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v18,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 15
# arguments: #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#25772 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_use_dense#25772, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_131df1c55d654f2abcbc80b9f002c608(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            v17[v28] <<Finch.initwrite(false)>>= v0[v28]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v17,v16
    end
end)

# block kernel 16
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#25774 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#25772 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#25773 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_to_sparse#25773, #remaining_use_dense#25772, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_610e79cc937a4768a5aa35adae6f42fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v30 = 1:v21
            v0[v30] &= !(v1[v30])
        end
        v17 .= 0
        for v31 = 1:v20
            v17[] += !isequal(v0[v31],false)
        end
        v18[] := (v17[] > (0.1 * finch_size(v0,0)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v19,v18,v12,v13,v14,v1,v15,v0,v16
    end
end)

# block kernel 17
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#25772 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_use_dense#25772, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_7e5eb6fad81e43ccb4e072ec0eceed3c

# block kernel 18
# arguments: #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_6e580dbfd2fd41929d7fa9562209074e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        for v27 = 1:v18
            v0[v27] &= !(v1[v27])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v1,v14,v15,v16
    end
end)

# block kernel 19
# arguments: #remaining_stored#25775 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#25772 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_use_dense#25772, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_5247fa5bfa4644c79231692a0a48489c

# block kernel 20
# arguments: #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#25772 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_use_dense#25772, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_131df1c55d654f2abcbc80b9f002c608

# block kernel 21
# arguments: #remaining_use_dense#25772 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, #remaining_use_dense#25772, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_e7890cb5e17343de8e48045d60494179(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v18,v0,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 22
# arguments: #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#25798 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#25799 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#25800 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #push_pull_condition#25800, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_cfb1ddeee84745d4b7f9740192be383d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1))
        v19[] := (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v20[] := (v18[] <= v19[])
        return v6,v3,v7,v8,v9,v0,v5,v2,v10,v20,v11,v12,v4,v13,v14,v15,v16,v1,v17
    end
end)

# block kernel 23
# arguments: #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_35dc29e248024b0a8c56f8d17bc80218(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_8b69b2fd6b24474fb0a5698d262bb8d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#25802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#25805 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#25806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#25807 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #push_pull_condition#25807, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_44509b42a71f4320ac5280177e070bb9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v20[] := (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v21[] := (v19[] <= v20[])
        return v6,v7,v3,v8,v9,v0,v5,v10,v11,v21,v12,v13,v4,v14,v15,v16,v17,v1,v18
    end
end)

# block kernel 26
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_a8c78cbd98a548fd8ab1f66026364226(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_77421641e1e04dc6b7eb7d8459e37263(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #degree#25760, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_199d174e827148d1b25b3e9601372bd9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#25782 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#25780 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#25781 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_to_sparse#25781, #frontier_use_dense#25780, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_bb6c848932114072b5ca92bb7b2ee058(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v31)
        v17 .= false
        for v32 = 1:v21
            v17[v32] <<Finch.initwrite(false)>>= Finch.and(v0[v32],(v1[v32] <= v2[]))
        end
        v18 .= 0
        for v33 = 1:v31
            v18[] += !isequal(v17[v33],false)
        end
        v19[] := (v18[] > (0.1 * finch_size(v17,0)))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v3,v4,v5,v6,v7,v8,v9,v17,v20,v19,v10,v11,v12,v13,v14,v15,v2,v0,v16
    end
end)

# block kernel 30
# arguments: #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#25780 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_use_dense#25780, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_b551d3b23e494e65978627edcc91f1d1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_a2d285188bd54ea8a07ad86acad1d44f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #frontier_stored#25783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#25780 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_use_dense#25780, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_9c7c8c1dcab74d3fa3f33b9b5b2638d9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v18,v10,v11,v12,v13,v14,v1,v15,v16,v17
    end
end)

# block kernel 33
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#25780 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_use_dense#25780, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_817f1044277a4976ac0325b2624b5797(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            v17[v28] <<Finch.initwrite(false)>>= v0[v28]
        end
        return v1,v2,v3,v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16
    end
end)

# block kernel 34
# arguments: #frontier_use_dense#25780 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_45734dec041f40239e358a390b40b078(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v18,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 35
# arguments: #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##remaining_alt#25769_stored#25809 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#25812 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#25813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#25814 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #push_pull_condition#25814, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_fe23812c2f6a481881d3f213a8d85f94(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19[] := (max(min(finch_size(v0,0),v1[]),1) * max(min(finch_size(v2,0),v3[]),1))
        v20[] := (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v21[] := (v19[] <= v20[])
        return v6,v7,v8,v3,v9,v0,v5,v2,v10,v21,v11,v12,v4,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 36
# arguments: #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_d6fb831276674703be9046ad41e7fa68(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_e52b9ab637b7413db8817fe406c2ca57(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##remaining_alt#25769_stored#25816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#25817 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#25820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#25821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#25822 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #push_pull_condition#25822, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_49d1eeb47d1b499da1d118ec21804b81(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20[] := (max(min(finch_size(v0,0),v1[]),1) * max(min(v2[],v3[]),1))
        v21[] := (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v22[] := (v20[] <= v21[])
        return v6,v7,v8,v9,v3,v0,v5,v10,v11,v22,v12,v13,v4,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 39
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_83d7e9db316a468f811c81a8b2a21e0a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_9ed1a803d43a49b6a8305e22b58e75b9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #degree#25760, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_3f1e28a2dc5a4fb4b190ab12b2e8718e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31)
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
# arguments: #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#25786 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#25784 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#25785 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_to_sparse#25785, #frontier_use_dense#25784, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_23101651db72484eae68fea7e3f00886(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v31)
        v17 .= false
        for v32 = 1:v21
            v17[v32] <<Finch.initwrite(false)>>= Finch.and(v0[v32],(v1[v32] <= v2[]))
        end
        v18 .= 0
        for v33 = 1:v31
            v18[] += !isequal(v17[v33],false)
        end
        v19[] := (v18[] > (0.1 * finch_size(v17,0)))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v3,v4,v5,v6,v7,v8,v9,v17,v20,v19,v0,v10,v11,v12,v13,v14,v2,v15,v16
    end
end)

# block kernel 43
# arguments: #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#25784 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_use_dense#25784, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_b551d3b23e494e65978627edcc91f1d1

# block kernel 44
# arguments: #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_c50267fd62a34bcc8d85591e8cf507b3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #frontier_stored#25787 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#25784 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_use_dense#25784, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_9c7c8c1dcab74d3fa3f33b9b5b2638d9

# block kernel 46
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#25784 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_use_dense#25784, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_817f1044277a4976ac0325b2624b5797

# block kernel 47
# arguments: #frontier_use_dense#25784 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_45734dec041f40239e358a390b40b078

# block kernel 48
# arguments: #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_461c7924ef0a454a88b96cccdfef9715(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        for v29 = 1:v19
            v18[] += v0[v29]
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v18,v15,v16,v17
    end
end)

# block kernel 49
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_b2fd79862ac54c4686b1da3998c44bff(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        for v29 = 1:v19
            v18[] += v0[v29]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v18,v15,v16,v17
    end
end)

# block kernel 50
# arguments: frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#25768 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #condition#25768, #frontier_alt#25777, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_dense#25771, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_bcc033846eb5497aa5b2f1f90eca647e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v4,v5,v6,v7,v19,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18
    end
end)

# block kernel 51
# arguments: #remaining_in_dense#25771 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_alt#25776 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_in_dense#25779, #remaining_alt#25769, #remaining_in_alt#25776, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_e83a6f4a504244f5925222e49ab3fb75(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 52
# arguments: #remaining_alt#25769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#25779 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #frontier_in_dense#25779, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_57e127da8868431a83643ea6726e015b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v23 = 1:v15
            v14[v23] <<Finch.initwrite(false)>>= v0[v23]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v13
    end
end)

# block kernel 53
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#25788_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25795_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25801_stored#25803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25808_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25815_stored#25818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25788 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#25767 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25788_stored#25790, ##G_T#25795_stored#25796, ##G_T#25801_stored#25803, ##G_T#25808_stored#25810, ##G_T#25815_stored#25818, #G_T#25788, #G_stored#25791, #condition#25767, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_b03c556a2d194d27a778e9e9f294f865(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
    local _init_arg_25765, decomp, degree, remaining, remaining_count, k, _condition_25767, _G_T_25788, _G_stored_25791, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, frontier, frontier_count, _condition_25768, _init_arg_25770, _remaining_alt_25769, _remaining_in_dense_25771, _init_arg_25778, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_count_25759, _frontier_stored_25789, _push_pull_cost_25792, _push_pull_cost_25793, _push_pull_condition_25794, delta, _degree_25760, _remaining_nnz_25774, _remaining_use_dense_25772, _remaining_to_sparse_25773, _remaining_stored_25775, _push_pull_cost_25798, _push_pull_cost_25799, _push_pull_condition_25800, _frontier_stored_25802, _push_pull_cost_25805, _push_pull_cost_25806, _push_pull_condition_25807, _frontier_nnz_25782, _frontier_use_dense_25780, _frontier_to_sparse_25781, _frontier_stored_25783, __remaining_alt_25769_stored_25809, _push_pull_cost_25812, _push_pull_cost_25813, _push_pull_condition_25814, __remaining_alt_25769_stored_25816, _frontier_stored_25817, _push_pull_cost_25820, _push_pull_cost_25821, _push_pull_condition_25822, _frontier_nnz_25786, _frontier_use_dense_25784, _frontier_to_sparse_25785, _frontier_stored_25787, _remaining_in_alt_25776
    glam_args = (G, )
    _init_arg_25765 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_25765, G, ) = kernel_ce940966c64b46d0971b5ec208708e6a(G, _init_arg_25765)
    decomp = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_25765[]))), Int(_init_arg_25765[])))
    _init_arg_25765 = glam_release!(_init_arg_25765, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    k = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_25767 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_25767, G, decomp, degree, k, remaining, remaining_count, ) = kernel_464969591185417086244c8531051184(G, decomp, degree, remaining, remaining_count, k, _condition_25767, finch_size(G, 0), finch_size(G, 1), finch_size(degree, 0), finch_size(remaining, 0))
    _G_T_25788 = glam_transpose(G, (1, 0,))
    _G_stored_25791 = glam_dimension_size(G, 1)
    __G_T_25788_stored_25790 = glam_dimension_size(_G_T_25788, 1)
    __G_T_25795_stored_25796 = glam_dimension_size(_G_T_25788, 1)
    __G_T_25801_stored_25803 = glam_dimension_size(_G_T_25788, 1)
    __G_T_25808_stored_25810 = glam_dimension_size(_G_T_25788, 1)
    __G_T_25815_stored_25818 = glam_dimension_size(_G_T_25788, 1)
    while _condition_25767[]
        _condition_25767 = glam_release!(_condition_25767, glam_args)
        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(degree, 0), ))
        frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_25768 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_25770 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _condition_25768, _init_arg_25770, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_2259d99c79624e6ba26e8f05aaacca8a(k, degree, remaining, decomp, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, G, remaining_count, frontier, frontier_count, _condition_25768, _init_arg_25770, finch_size(degree, 0), finch_size(remaining, 0), finch_size(frontier, 0))
        _remaining_alt_25769 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_25770[]))), Int(_init_arg_25770[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_25770[])), Finch.PlusOneVector(Int64[])))
        _init_arg_25770 = glam_release!(_init_arg_25770, glam_args)
        _remaining_in_dense_25771 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_25778 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _condition_25768, _init_arg_25778, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_8b5468c74c5d43daa72476f23f5ebd54(frontier, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _condition_25768, _remaining_alt_25769, G, decomp, degree, frontier_count, k, remaining, remaining_count, _remaining_in_dense_25771, _init_arg_25778)
        _frontier_alt_25777 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_25778[]))), Int(_init_arg_25778[])))
        _init_arg_25778 = glam_release!(_init_arg_25778, glam_args)
        _frontier_in_dense_25779 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _condition_25768, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_3fe98d6c763e4bba8e0e2a7f576dc2be(__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _condition_25768, _frontier_alt_25777, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, _frontier_in_dense_25779)
        while _condition_25768[]
            _condition_25768 = glam_release!(_condition_25768, glam_args)
            _remaining_count_25759 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            glam_release!(remaining_count, glam_args)
            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_763c225dfcc645e3900d1553dae4392f(remaining_count, frontier_count, remaining, frontier, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, k, _remaining_count_25759, finch_size(frontier, 0))
            frontier_count = glam_release!(frontier_count, glam_args)
            _frontier_stored_25789 = glam_dimension_size(frontier, 0)
            _push_pull_cost_25792 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _push_pull_cost_25793 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _push_pull_condition_25794 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _push_pull_condition_25794, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_dbb8b3cd66b6492482d9b376c0176683(_G_T_25788, remaining, _frontier_stored_25789, __G_T_25788_stored_25790, G, _G_stored_25791, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, decomp, degree, frontier, k, remaining_count, _push_pull_cost_25792, _push_pull_cost_25793, _push_pull_condition_25794)
            _frontier_stored_25789 = glam_release!(_frontier_stored_25789, glam_args)
            _push_pull_cost_25792 = glam_release!(_push_pull_cost_25792, glam_args)
            _push_pull_cost_25793 = glam_release!(_push_pull_cost_25793, glam_args)
            if _push_pull_condition_25794[]
                _push_pull_condition_25794 = glam_release!(_push_pull_condition_25794, glam_args)
                delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_25788, 0), ))
                (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, delta, k, remaining, remaining_count, ) = kernel_3e76debf6264452b978b4661bbc72860(frontier, _G_T_25788, remaining, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_25788, 0))
                frontier = glam_release!(frontier, glam_args)
            else
                _push_pull_condition_25794 = glam_release!(_push_pull_condition_25794, glam_args)
                delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, delta, k, remaining, remaining_count, ) = kernel_465b9c5395b444aba580b5d2f753e0a8(frontier, G, remaining, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                frontier = glam_release!(frontier, glam_args)
            end
            _degree_25760 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
            frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_25768 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(degree, glam_args)
            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _condition_25768, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_6f4e56832eb448b9b29594557cec65e2(remaining, degree, delta, k, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, remaining_count, _degree_25760, frontier, frontier_count, _condition_25768, finch_size(remaining, 0), finch_size(frontier, 0))
            delta = glam_release!(delta, glam_args)
            while _condition_25768[]
                _condition_25768 = glam_release!(_condition_25768, glam_args)
                _remaining_count_25759 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                glam_release!(remaining_count, glam_args)
                (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_754cf47c1579442a8e777e5f3d7d0f77(remaining_count, frontier_count, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, _remaining_count_25759)
                frontier_count = glam_release!(frontier_count, glam_args)
                if _frontier_in_dense_25779[]
                    if _remaining_in_dense_25771[]
                        _remaining_in_dense_25771 = glam_release!(_remaining_in_dense_25771, glam_args)
                        _remaining_nnz_25774 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_25772 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_25773 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_to_sparse_25773, _remaining_use_dense_25772, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a5c3f7629ea34bf886ac74296c80c720(remaining, _frontier_alt_25777, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_in_dense_25779, _remaining_alt_25769, G, decomp, degree, frontier, k, remaining_count, _remaining_nnz_25774, _remaining_use_dense_25772, _remaining_to_sparse_25773, finch_size(remaining, 0), finch_size(_frontier_alt_25777, 0))
                        _remaining_nnz_25774 = glam_release!(_remaining_nnz_25774, glam_args)
                        if _remaining_to_sparse_25773[]
                            _remaining_to_sparse_25773 = glam_release!(_remaining_to_sparse_25773, glam_args)
                            _remaining_alt_25769 = glam_release!(_remaining_alt_25769, glam_args)
                            _remaining_alt_25769 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_use_dense_25772, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_7e5eb6fad81e43ccb4e072ec0eceed3c(remaining, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_use_dense_25772, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_25769, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_25773 = glam_release!(_remaining_to_sparse_25773, glam_args)
                        end
                    else
                        _remaining_in_dense_25771 = glam_release!(_remaining_in_dense_25771, glam_args)
                        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_3e1c1d79228e4526be92ea099bd9aac2(_remaining_alt_25769, _frontier_alt_25777, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_in_dense_25779, G, decomp, degree, frontier, k, remaining, remaining_count, finch_size(_frontier_alt_25777, 0))
                        _remaining_stored_25775 = glam_dimension_size(_remaining_alt_25769, 0)
                        _remaining_use_dense_25772 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_use_dense_25772, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_5247fa5bfa4644c79231692a0a48489c(_remaining_stored_25775, _remaining_alt_25769, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_25772)
                        _remaining_stored_25775 = glam_release!(_remaining_stored_25775, glam_args)
                        if _remaining_use_dense_25772[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_25769, 0), ))
                            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_use_dense_25772, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_131df1c55d654f2abcbc80b9f002c608(_remaining_alt_25769, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_use_dense_25772, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_25769, 0))
                        end
                    end
                else
                    if _remaining_in_dense_25771[]
                        _remaining_in_dense_25771 = glam_release!(_remaining_in_dense_25771, glam_args)
                        _remaining_nnz_25774 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_25772 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_25773 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_to_sparse_25773, _remaining_use_dense_25772, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_610e79cc937a4768a5aa35adae6f42fb(remaining, frontier, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, G, decomp, degree, k, remaining_count, _remaining_nnz_25774, _remaining_use_dense_25772, _remaining_to_sparse_25773, finch_size(remaining, 0), finch_size(frontier, 0))
                        _remaining_nnz_25774 = glam_release!(_remaining_nnz_25774, glam_args)
                        if _remaining_to_sparse_25773[]
                            _remaining_to_sparse_25773 = glam_release!(_remaining_to_sparse_25773, glam_args)
                            _remaining_alt_25769 = glam_release!(_remaining_alt_25769, glam_args)
                            _remaining_alt_25769 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_use_dense_25772, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_7e5eb6fad81e43ccb4e072ec0eceed3c(remaining, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_use_dense_25772, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_25769, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_25773 = glam_release!(_remaining_to_sparse_25773, glam_args)
                        end
                    else
                        _remaining_in_dense_25771 = glam_release!(_remaining_in_dense_25771, glam_args)
                        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_6e580dbfd2fd41929d7fa9562209074e(_remaining_alt_25769, frontier, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, G, decomp, degree, k, remaining, remaining_count, finch_size(frontier, 0))
                        _remaining_stored_25775 = glam_dimension_size(_remaining_alt_25769, 0)
                        _remaining_use_dense_25772 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_use_dense_25772, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_5247fa5bfa4644c79231692a0a48489c(_remaining_stored_25775, _remaining_alt_25769, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_25772)
                        _remaining_stored_25775 = glam_release!(_remaining_stored_25775, glam_args)
                        if _remaining_use_dense_25772[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_25769, 0), ))
                            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_use_dense_25772, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_131df1c55d654f2abcbc80b9f002c608(_remaining_alt_25769, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_use_dense_25772, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_25769, 0))
                        end
                    end
                end
                _remaining_in_dense_25771 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, _remaining_use_dense_25772, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e7890cb5e17343de8e48045d60494179(_remaining_use_dense_25772, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_25771)
                if _remaining_use_dense_25772[]
                    _remaining_use_dense_25772 = glam_release!(_remaining_use_dense_25772, glam_args)
                    if _frontier_in_dense_25779[]
                        _push_pull_cost_25798 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_25799 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_25800 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _push_pull_condition_25800, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_cfb1ddeee84745d4b7f9740192be383d(_G_T_25788, remaining, _frontier_alt_25777, __G_T_25795_stored_25796, G, _G_stored_25791, __G_T_25788_stored_25790, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, decomp, degree, frontier, k, remaining_count, _push_pull_cost_25798, _push_pull_cost_25799, _push_pull_condition_25800)
                        _push_pull_cost_25798 = glam_release!(_push_pull_cost_25798, glam_args)
                        _push_pull_cost_25799 = glam_release!(_push_pull_cost_25799, glam_args)
                        if _push_pull_condition_25800[]
                            _push_pull_condition_25800 = glam_release!(_push_pull_condition_25800, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_25788, 0), ))
                            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_35dc29e248024b0a8c56f8d17bc80218(_frontier_alt_25777, _G_T_25788, remaining, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_stored_25791, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_25777, 0), finch_size(_G_T_25788, 0))
                        else
                            _push_pull_condition_25800 = glam_release!(_push_pull_condition_25800, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_8b69b2fd6b24474fb0a5698d262bb8d6(_frontier_alt_25777, G, remaining, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_25777, 0), finch_size(G, 1))
                        end
                    else
                        _frontier_stored_25802 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_25805 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_25806 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_25807 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _push_pull_condition_25807, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_44509b42a71f4320ac5280177e070bb9(_G_T_25788, remaining, _frontier_stored_25802, __G_T_25801_stored_25803, G, _G_stored_25791, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, decomp, degree, frontier, k, remaining_count, _push_pull_cost_25805, _push_pull_cost_25806, _push_pull_condition_25807)
                        _frontier_stored_25802 = glam_release!(_frontier_stored_25802, glam_args)
                        _push_pull_cost_25805 = glam_release!(_push_pull_cost_25805, glam_args)
                        _push_pull_cost_25806 = glam_release!(_push_pull_cost_25806, glam_args)
                        if _push_pull_condition_25807[]
                            _push_pull_condition_25807 = glam_release!(_push_pull_condition_25807, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_25788, 0), ))
                            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_a8c78cbd98a548fd8ab1f66026364226(frontier, _G_T_25788, remaining, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_25788, 0))
                        else
                            _push_pull_condition_25807 = glam_release!(_push_pull_condition_25807, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_77421641e1e04dc6b7eb7d8459e37263(frontier, G, remaining, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                        end
                    end
                    _degree_25760 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
                    (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _degree_25760, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_199d174e827148d1b25b3e9601372bd9(remaining, degree, delta, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, frontier, k, remaining_count, _degree_25760, finch_size(remaining, 0), finch_size(_degree_25760, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_25779[]
                        _frontier_in_dense_25779 = glam_release!(_frontier_in_dense_25779, glam_args)
                        _frontier_alt_25777 = glam_release!(_frontier_alt_25777, glam_args)
                        _frontier_alt_25777 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(remaining, 0), ))
                        _frontier_nnz_25782 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_25780 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_25781 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_to_sparse_25781, _frontier_use_dense_25780, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_bb6c848932114072b5ca92bb7b2ee058(remaining, _degree_25760, k, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, remaining_count, _frontier_alt_25777, _frontier_nnz_25782, _frontier_use_dense_25780, _frontier_to_sparse_25781, finch_size(remaining, 0), finch_size(_frontier_alt_25777, 0))
                        _degree_25760 = glam_release!(_degree_25760, glam_args)
                        _frontier_nnz_25782 = glam_release!(_frontier_nnz_25782, glam_args)
                        if _frontier_to_sparse_25781[]
                            _frontier_to_sparse_25781 = glam_release!(_frontier_to_sparse_25781, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_25777, 0), ))
                            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_use_dense_25780, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_b551d3b23e494e65978627edcc91f1d1(_frontier_alt_25777, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_use_dense_25780, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_25777, 0))
                        else
                            _frontier_to_sparse_25781 = glam_release!(_frontier_to_sparse_25781, glam_args)
                        end
                    else
                        _frontier_in_dense_25779 = glam_release!(_frontier_in_dense_25779, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a2d285188bd54ea8a07ad86acad1d44f(remaining, _degree_25760, k, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, remaining_count, frontier, finch_size(remaining, 0))
                        _degree_25760 = glam_release!(_degree_25760, glam_args)
                        _frontier_stored_25783 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_25780 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_use_dense_25780, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9c7c8c1dcab74d3fa3f33b9b5b2638d9(_frontier_stored_25783, frontier, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_25780)
                        _frontier_stored_25783 = glam_release!(_frontier_stored_25783, glam_args)
                        if _frontier_use_dense_25780[]
                            _frontier_alt_25777 = glam_release!(_frontier_alt_25777, glam_args)
                            _frontier_alt_25777 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_use_dense_25780, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_817f1044277a4976ac0325b2624b5797(frontier, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_use_dense_25780, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_25777, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_25779 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_45734dec041f40239e358a390b40b078(_frontier_use_dense_25780, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_25779)
                    _frontier_use_dense_25780 = glam_release!(_frontier_use_dense_25780, glam_args)
                else
                    _remaining_use_dense_25772 = glam_release!(_remaining_use_dense_25772, glam_args)
                    if _frontier_in_dense_25779[]
                        __remaining_alt_25769_stored_25809 = glam_dimension_size(_remaining_alt_25769, 0)
                        _push_pull_cost_25812 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_25813 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_25814 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _push_pull_condition_25814, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_fe23812c2f6a481881d3f213a8d85f94(_G_T_25788, __remaining_alt_25769_stored_25809, _frontier_alt_25777, __G_T_25808_stored_25810, G, _G_stored_25791, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25815_stored_25818, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_25812, _push_pull_cost_25813, _push_pull_condition_25814)
                        __remaining_alt_25769_stored_25809 = glam_release!(__remaining_alt_25769_stored_25809, glam_args)
                        _push_pull_cost_25812 = glam_release!(_push_pull_cost_25812, glam_args)
                        _push_pull_cost_25813 = glam_release!(_push_pull_cost_25813, glam_args)
                        if _push_pull_condition_25814[]
                            _push_pull_condition_25814 = glam_release!(_push_pull_condition_25814, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_25788, 0), ))
                            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_d6fb831276674703be9046ad41e7fa68(_frontier_alt_25777, _G_T_25788, _remaining_alt_25769, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_stored_25791, _frontier_in_dense_25779, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_25777, 0), finch_size(_G_T_25788, 0))
                        else
                            _push_pull_condition_25814 = glam_release!(_push_pull_condition_25814, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_e52b9ab637b7413db8817fe406c2ca57(_frontier_alt_25777, G, _remaining_alt_25769, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_in_dense_25779, _remaining_in_dense_25771, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_25777, 0), finch_size(G, 1))
                        end
                    else
                        __remaining_alt_25769_stored_25816 = glam_dimension_size(_remaining_alt_25769, 0)
                        _frontier_stored_25817 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_25820 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_25821 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_25822 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _push_pull_condition_25822, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_49d1eeb47d1b499da1d118ec21804b81(_G_T_25788, __remaining_alt_25769_stored_25816, _frontier_stored_25817, __G_T_25815_stored_25818, G, _G_stored_25791, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_25820, _push_pull_cost_25821, _push_pull_condition_25822)
                        __remaining_alt_25769_stored_25816 = glam_release!(__remaining_alt_25769_stored_25816, glam_args)
                        _frontier_stored_25817 = glam_release!(_frontier_stored_25817, glam_args)
                        _push_pull_cost_25820 = glam_release!(_push_pull_cost_25820, glam_args)
                        _push_pull_cost_25821 = glam_release!(_push_pull_cost_25821, glam_args)
                        if _push_pull_condition_25822[]
                            _push_pull_condition_25822 = glam_release!(_push_pull_condition_25822, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_25788, 0), ))
                            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_83d7e9db316a468f811c81a8b2a21e0a(frontier, _G_T_25788, _remaining_alt_25769, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_in_dense_25771, G, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_25788, 0))
                        else
                            _push_pull_condition_25822 = glam_release!(_push_pull_condition_25822, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_9ed1a803d43a49b6a8305e22b58e75b9(frontier, G, _remaining_alt_25769, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_in_dense_25771, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                        end
                    end
                    _degree_25760 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_remaining_alt_25769, 0), ))
                    (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _degree_25760, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_3f1e28a2dc5a4fb4b190ab12b2e8718e(_remaining_alt_25769, degree, delta, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_in_dense_25771, G, decomp, frontier, k, remaining, remaining_count, _degree_25760, finch_size(_remaining_alt_25769, 0), finch_size(_degree_25760, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_25779[]
                        _frontier_in_dense_25779 = glam_release!(_frontier_in_dense_25779, glam_args)
                        _frontier_alt_25777 = glam_release!(_frontier_alt_25777, glam_args)
                        _frontier_alt_25777 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_25769, 0), ))
                        _frontier_nnz_25786 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_25784 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_25785 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_to_sparse_25785, _frontier_use_dense_25784, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_23101651db72484eae68fea7e3f00886(_remaining_alt_25769, _degree_25760, k, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _remaining_in_dense_25771, G, decomp, degree, frontier, remaining, remaining_count, _frontier_alt_25777, _frontier_nnz_25786, _frontier_use_dense_25784, _frontier_to_sparse_25785, finch_size(_remaining_alt_25769, 0), finch_size(_frontier_alt_25777, 0))
                        _degree_25760 = glam_release!(_degree_25760, glam_args)
                        _frontier_nnz_25786 = glam_release!(_frontier_nnz_25786, glam_args)
                        if _frontier_to_sparse_25785[]
                            _frontier_to_sparse_25785 = glam_release!(_frontier_to_sparse_25785, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_25777, 0), ))
                            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_use_dense_25784, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_b551d3b23e494e65978627edcc91f1d1(_frontier_alt_25777, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_use_dense_25784, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_25777, 0))
                        else
                            _frontier_to_sparse_25785 = glam_release!(_frontier_to_sparse_25785, glam_args)
                        end
                    else
                        _frontier_in_dense_25779 = glam_release!(_frontier_in_dense_25779, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_remaining_alt_25769, 0), ))
                        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c50267fd62a34bcc8d85591e8cf507b3(_remaining_alt_25769, _degree_25760, k, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _remaining_in_dense_25771, G, decomp, degree, remaining, remaining_count, frontier, finch_size(_remaining_alt_25769, 0))
                        _degree_25760 = glam_release!(_degree_25760, glam_args)
                        _frontier_stored_25787 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_25784 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_use_dense_25784, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9c7c8c1dcab74d3fa3f33b9b5b2638d9(_frontier_stored_25787, frontier, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_25784)
                        _frontier_stored_25787 = glam_release!(_frontier_stored_25787, glam_args)
                        if _frontier_use_dense_25784[]
                            _frontier_alt_25777 = glam_release!(_frontier_alt_25777, glam_args)
                            _frontier_alt_25777 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_use_dense_25784, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_817f1044277a4976ac0325b2624b5797(frontier, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_use_dense_25784, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_25777, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_25779 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_45734dec041f40239e358a390b40b078(_frontier_use_dense_25784, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_25779)
                    _frontier_use_dense_25784 = glam_release!(_frontier_use_dense_25784, glam_args)
                end
                if _frontier_in_dense_25779[]
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_461c7924ef0a454a88b96cccdfef9715(_frontier_alt_25777, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, frontier_count, finch_size(_frontier_alt_25777, 0))
                else
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_b2fd79862ac54c4686b1da3998c44bff(frontier, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, k, remaining, remaining_count, frontier_count, finch_size(frontier, 0))
                end
                _condition_25768 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _condition_25768, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_bcc033846eb5497aa5b2f1f90eca647e(frontier_count, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_alt_25777, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_dense_25771, G, decomp, degree, frontier, k, remaining, remaining_count, _condition_25768)
            end
            _condition_25768 = glam_release!(_condition_25768, glam_args)
            break
        end
        _condition_25768 = glam_release!(_condition_25768, glam_args)
        _remaining_in_alt_25776 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_in_dense_25779, _remaining_alt_25769, _remaining_in_alt_25776, G, decomp, degree, k, remaining, remaining_count, ) = kernel_e83a6f4a504244f5925222e49ab3fb75(_remaining_in_dense_25771, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_in_dense_25779, _remaining_alt_25769, G, decomp, degree, k, remaining, remaining_count, _remaining_in_alt_25776)
        _frontier_alt_25777 = glam_release!(_frontier_alt_25777, glam_args)
        _remaining_in_dense_25771 = glam_release!(_remaining_in_dense_25771, glam_args)
        frontier = glam_release!(frontier, glam_args)
        frontier_count = glam_release!(frontier_count, glam_args)
        if _remaining_in_alt_25776[]
            _remaining_in_alt_25776 = glam_release!(_remaining_in_alt_25776, glam_args)
            remaining = glam_release!(remaining, glam_args)
            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_25769, 0), ))
            (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_in_dense_25779, G, decomp, degree, k, remaining, remaining_count, ) = kernel_57e127da8868431a83643ea6726e015b(_remaining_alt_25769, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _frontier_in_dense_25779, G, decomp, degree, k, remaining_count, remaining, finch_size(_remaining_alt_25769, 0))
            _remaining_alt_25769 = glam_release!(_remaining_alt_25769, glam_args)
        else
            _remaining_in_alt_25776 = glam_release!(_remaining_in_alt_25776, glam_args)
            _remaining_alt_25769 = glam_release!(_remaining_alt_25769, glam_args)
        end
        if _frontier_in_dense_25779[]
            _frontier_in_dense_25779 = glam_release!(_frontier_in_dense_25779, glam_args)
        else
            _frontier_in_dense_25779 = glam_release!(_frontier_in_dense_25779, glam_args)
        end
        _condition_25767 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, _condition_25767, G, decomp, degree, k, remaining, remaining_count, ) = kernel_b03c556a2d194d27a778e9e9f294f865(remaining_count, __G_T_25788_stored_25790, __G_T_25795_stored_25796, __G_T_25801_stored_25803, __G_T_25808_stored_25810, __G_T_25815_stored_25818, _G_T_25788, _G_stored_25791, G, decomp, degree, k, remaining, _condition_25767)
    end
    _condition_25767 = glam_release!(_condition_25767, glam_args)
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
