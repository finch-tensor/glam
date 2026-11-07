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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#28862 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#28862, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_b19d07cc7f4f4806b6b031eda65f34db(v0,v1)
        v1[] := finch_size(v0,0)
        return v1,v0
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28864 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#28864, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_70a852a65902492e8396b6c428cc4f8e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v11)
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
# arguments: k :: FiberTensorFType(ElementLevelFType(fv=0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28865 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#28867 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #condition#28865, #init_arg#28867, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_71e3892663ac409a9727cdd0e2e695ea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#28865 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#28875 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #condition#28865, #init_arg#28875, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_8056223284ff4f1ea32372524b8b65ae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := true
        v18[] := finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v18,v9,v17,v10,v11,v12,v0,v13,v14,v15,v16
    end
end)

# block kernel 4
# arguments: ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#28865 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #condition#28865, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_72768566c64740a7891b25c3fd30df36(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19[] := false
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 5
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_count#28856 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_f6e0fb0ffbfb40299df5126d68dd4082(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v19[] := (v0[] - v1[])
        for v30 = 1:v21
            v2[v30] &= !(v3[v30])
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v3,v18,v2,v19
    end
end)

# block kernel 6
# arguments: #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#28886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#28889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#28890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#28891 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #push_pull_condition#28891, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_3b9b5dab9a8d4a56b01ef2641d1c3f30(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v20[] := (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v21[] := (v19[] <= v20[])
        return v3,v6,v7,v8,v9,v0,v5,v10,v11,v21,v12,v13,v4,v14,v15,v16,v17,v1,v18
    end
end)

# block kernel 7
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, delta, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_987bdbc409e64956b229cf7486587e3c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, delta, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_0295a4eb2d8e4e878493e7bd8f541e80(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#28857 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28865 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #condition#28865, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_680e65f01fbd444097616ee5bbaa9e89(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v33)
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
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_count#28856 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_56769835205f45c6b4c35108d114ba13(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19[] := (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 11
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#28871 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#28869 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#28870 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_to_sparse#28870, #remaining_use_dense#28869, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_bf0c88bc9b2f4acea921aa3f34860b28(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#28869 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_use_dense#28869, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_4327599768a34f369c5ea10dd5739a97(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_48056e31cc2b4e399408f28edd186b66(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        for v27 = 1:v18
            v0[v27] &= !(v1[v27])
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 14
# arguments: #remaining_stored#28872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#28869 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_use_dense#28869, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_86dca2e8e9cc428d8188bf9de36196e5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v18,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 15
# arguments: #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#28869 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_use_dense#28869, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_e7f60642fa45474ba7665598b4af0000(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            v17[v28] <<Finch.initwrite(false)>>= v0[v28]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v17,v16
    end
end)

# block kernel 16
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#28871 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#28869 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#28870 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_to_sparse#28870, #remaining_use_dense#28869, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_13e73f83c9bd41f7b24626ce92a3b7a0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#28869 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_use_dense#28869, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_4327599768a34f369c5ea10dd5739a97

# block kernel 18
# arguments: #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_deade0bc82ca438dac5b6d77aacff124(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        for v27 = 1:v18
            v0[v27] &= !(v1[v27])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v1,v14,v15,v16
    end
end)

# block kernel 19
# arguments: #remaining_stored#28872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#28869 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_use_dense#28869, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_86dca2e8e9cc428d8188bf9de36196e5

# block kernel 20
# arguments: #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#28869 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_use_dense#28869, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_e7f60642fa45474ba7665598b4af0000

# block kernel 21
# arguments: #remaining_use_dense#28869 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, #remaining_use_dense#28869, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_03b5c2ab95b54d21ae1e21f58323c6e3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v18,v0,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 22
# arguments: #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#28895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#28896 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#28897 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #push_pull_condition#28897, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_c00433920ccc4d3ea31be201d081eccd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1))
        v19[] := (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v20[] := (v18[] <= v19[])
        return v6,v3,v7,v8,v9,v0,v5,v2,v10,v20,v11,v12,v4,v13,v14,v15,v16,v1,v17
    end
end)

# block kernel 23
# arguments: #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_d889695391d849649bdc3ab748f47d58(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_1c3bf7a2630e419e93f2857ebf38f202(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#28899 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#28902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#28903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#28904 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #push_pull_condition#28904, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_254298c7429347edba22ff7aa65a965c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v20[] := (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v21[] := (v19[] <= v20[])
        return v6,v7,v3,v8,v9,v0,v5,v10,v11,v21,v12,v13,v4,v14,v15,v16,v17,v1,v18
    end
end)

# block kernel 26
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_d8467c1a3ea149cabb6d25c458355552(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_22d19a8282de406eb4312de1915c745b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#28857 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #degree#28857, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_ff1d6e3d408548feaa00b6baa88c3c9b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#28857 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#28879 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#28877 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#28878 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_to_sparse#28878, #frontier_use_dense#28877, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_26d04c1379824f10a5a25281a76e2bfd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v31)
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
# arguments: #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#28877 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_use_dense#28877, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_1e5f8c05984346d2a98bd1215b5af9ed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#28857 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_1aaddfbdc8e74e9b8c3b2439848dcdcf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #frontier_stored#28880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#28877 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_use_dense#28877, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_8849b116c84246c6b5593b647315f614(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v18,v10,v11,v12,v13,v14,v1,v15,v16,v17
    end
end)

# block kernel 33
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#28877 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_use_dense#28877, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_0d461772324145c183af32e1bceff2dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            v17[v28] <<Finch.initwrite(false)>>= v0[v28]
        end
        return v1,v2,v3,v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16
    end
end)

# block kernel 34
# arguments: #frontier_use_dense#28877 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_b99105424c374782b5f10dc7749286c1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v18,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 35
# arguments: #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##remaining_alt#28866_stored#28906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#28909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#28910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#28911 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #push_pull_condition#28911, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_6785519db2894385bc5a0d6185653d32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19[] := (max(min(finch_size(v0,0),v1[]),1) * max(min(finch_size(v2,0),v3[]),1))
        v20[] := (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v21[] := (v19[] <= v20[])
        return v6,v7,v8,v3,v9,v0,v5,v2,v10,v21,v11,v12,v4,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 36
# arguments: #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_7c966e57713b409db9989fc0323e77e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_9e519fef5d6344339f215cbf615c4662(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##remaining_alt#28866_stored#28913 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#28914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#28917 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#28918 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#28919 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #push_pull_condition#28919, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_39392ed5283849e883531b937cbec300(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20[] := (max(min(finch_size(v0,0),v1[]),1) * max(min(v2[],v3[]),1))
        v21[] := (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v22[] := (v20[] <= v21[])
        return v6,v7,v8,v9,v3,v0,v5,v10,v11,v22,v12,v13,v4,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 39
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_03d7e8fceb42447ba6b9f4f117b85a6f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_47ab5be85faf434488f074e5c46f453e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#28857 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #degree#28857, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_9158defb084949d6a23a7cfae84ed746(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31)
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
# arguments: #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#28857 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#28883 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#28881 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#28882 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_to_sparse#28882, #frontier_use_dense#28881, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_7a5a0df5ce544ab393d8a19dd9e09a7b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v31)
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
# arguments: #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#28881 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_use_dense#28881, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_1e5f8c05984346d2a98bd1215b5af9ed

# block kernel 44
# arguments: #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#28857 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_dd33b063ad554c329a00422e5d66f0c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #frontier_stored#28884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#28881 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_use_dense#28881, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_8849b116c84246c6b5593b647315f614

# block kernel 46
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#28881 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_use_dense#28881, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_0d461772324145c183af32e1bceff2dc

# block kernel 47
# arguments: #frontier_use_dense#28881 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_b99105424c374782b5f10dc7749286c1

# block kernel 48
# arguments: #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_00f9a20769414eda88540f1fa5f0f970(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        for v29 = 1:v19
            v18[] += v0[v29]
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v18,v15,v16,v17
    end
end)

# block kernel 49
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_54c90ac2b2c44c27a7090e7bf2007f82(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        for v29 = 1:v19
            v18[] += v0[v29]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v18,v15,v16,v17
    end
end)

# block kernel 50
# arguments: frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28874 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28865 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #condition#28865, #frontier_alt#28874, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_dense#28868, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_fe66438f19f94d00980de9344bbf55f3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v4,v5,v6,v7,v19,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18
    end
end)

# block kernel 51
# arguments: #remaining_in_dense#28868 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_alt#28873 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_in_dense#28876, #remaining_alt#28866, #remaining_in_alt#28873, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_1ba1f1d9daf84bc882a8b0c8dd7ea9c5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 52
# arguments: #remaining_alt#28866 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#28876 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #frontier_in_dense#28876, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_e399e87e34834c11bc482db9e3656f71(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v23 = 1:v15
            v14[v23] <<Finch.initwrite(false)>>= v0[v23]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v13
    end
end)

# block kernel 53
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#28885_stored#28887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28892_stored#28893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28898_stored#28900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28905_stored#28907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28912_stored#28915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#28888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#28864 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28885_stored#28887, ##G_T#28892_stored#28893, ##G_T#28898_stored#28900, ##G_T#28905_stored#28907, ##G_T#28912_stored#28915, #G_T#28885, #G_stored#28888, #condition#28864, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_634ca99a9934428cb67db36be6f1175a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
    local _init_arg_28862, decomp, degree, remaining, remaining_count, k, _condition_28864, _G_T_28885, _G_stored_28888, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, frontier, frontier_count, _condition_28865, _init_arg_28867, _remaining_alt_28866, _remaining_in_dense_28868, _init_arg_28875, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_count_28856, _frontier_stored_28886, _push_pull_cost_28889, _push_pull_cost_28890, _push_pull_condition_28891, delta, _degree_28857, _remaining_nnz_28871, _remaining_use_dense_28869, _remaining_to_sparse_28870, _remaining_stored_28872, _push_pull_cost_28895, _push_pull_cost_28896, _push_pull_condition_28897, _frontier_stored_28899, _push_pull_cost_28902, _push_pull_cost_28903, _push_pull_condition_28904, _frontier_nnz_28879, _frontier_use_dense_28877, _frontier_to_sparse_28878, _frontier_stored_28880, __remaining_alt_28866_stored_28906, _push_pull_cost_28909, _push_pull_cost_28910, _push_pull_condition_28911, __remaining_alt_28866_stored_28913, _frontier_stored_28914, _push_pull_cost_28917, _push_pull_cost_28918, _push_pull_condition_28919, _frontier_nnz_28883, _frontier_use_dense_28881, _frontier_to_sparse_28882, _frontier_stored_28884, _remaining_in_alt_28873
    glam_args = (G, )
    _init_arg_28862 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_28862, G, ) = kernel_b19d07cc7f4f4806b6b031eda65f34db(G, _init_arg_28862)
    decomp = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_28862[]))), Int(_init_arg_28862[])))
    _init_arg_28862 = glam_release!(_init_arg_28862, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    k = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_28864 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_28864, G, decomp, degree, k, remaining, remaining_count, ) = kernel_70a852a65902492e8396b6c428cc4f8e(G, decomp, degree, remaining, remaining_count, k, _condition_28864, finch_size(G, 0), finch_size(G, 1), finch_size(degree, 0), finch_size(remaining, 0))
    _G_T_28885 = glam_transpose(G, (1, 0,))
    _G_stored_28888 = glam_dimension_size(G, 1)
    __G_T_28885_stored_28887 = glam_dimension_size(_G_T_28885, 1)
    __G_T_28892_stored_28893 = glam_dimension_size(_G_T_28885, 1)
    __G_T_28898_stored_28900 = glam_dimension_size(_G_T_28885, 1)
    __G_T_28905_stored_28907 = glam_dimension_size(_G_T_28885, 1)
    __G_T_28912_stored_28915 = glam_dimension_size(_G_T_28885, 1)
    while _condition_28864[]
        _condition_28864 = glam_release!(_condition_28864, glam_args)
        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(degree, 0), ))
        frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_28865 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_28867 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _condition_28865, _init_arg_28867, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_71e3892663ac409a9727cdd0e2e695ea(k, degree, remaining, decomp, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, G, remaining_count, frontier, frontier_count, _condition_28865, _init_arg_28867, finch_size(degree, 0), finch_size(remaining, 0), finch_size(frontier, 0))
        _remaining_alt_28866 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_28867[]))), Int(_init_arg_28867[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_28867[])), Finch.PlusOneVector(Int64[])))
        _init_arg_28867 = glam_release!(_init_arg_28867, glam_args)
        _remaining_in_dense_28868 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_28875 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _condition_28865, _init_arg_28875, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_8056223284ff4f1ea32372524b8b65ae(frontier, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _condition_28865, _remaining_alt_28866, G, decomp, degree, frontier_count, k, remaining, remaining_count, _remaining_in_dense_28868, _init_arg_28875)
        _frontier_alt_28874 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_28875[]))), Int(_init_arg_28875[])))
        _init_arg_28875 = glam_release!(_init_arg_28875, glam_args)
        _frontier_in_dense_28876 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _condition_28865, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_72768566c64740a7891b25c3fd30df36(__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _condition_28865, _frontier_alt_28874, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, _frontier_in_dense_28876)
        while _condition_28865[]
            _condition_28865 = glam_release!(_condition_28865, glam_args)
            _remaining_count_28856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            glam_release!(remaining_count, glam_args)
            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f6e0fb0ffbfb40299df5126d68dd4082(remaining_count, frontier_count, remaining, frontier, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, k, _remaining_count_28856, finch_size(frontier, 0))
            frontier_count = glam_release!(frontier_count, glam_args)
            _frontier_stored_28886 = glam_dimension_size(frontier, 0)
            _push_pull_cost_28889 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _push_pull_cost_28890 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _push_pull_condition_28891 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _push_pull_condition_28891, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_3b9b5dab9a8d4a56b01ef2641d1c3f30(_G_T_28885, remaining, _frontier_stored_28886, __G_T_28885_stored_28887, G, _G_stored_28888, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, decomp, degree, frontier, k, remaining_count, _push_pull_cost_28889, _push_pull_cost_28890, _push_pull_condition_28891)
            _frontier_stored_28886 = glam_release!(_frontier_stored_28886, glam_args)
            _push_pull_cost_28889 = glam_release!(_push_pull_cost_28889, glam_args)
            _push_pull_cost_28890 = glam_release!(_push_pull_cost_28890, glam_args)
            if _push_pull_condition_28891[]
                _push_pull_condition_28891 = glam_release!(_push_pull_condition_28891, glam_args)
                delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_28885, 0), ))
                (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, delta, k, remaining, remaining_count, ) = kernel_987bdbc409e64956b229cf7486587e3c(frontier, _G_T_28885, remaining, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_28885, 0))
                frontier = glam_release!(frontier, glam_args)
            else
                _push_pull_condition_28891 = glam_release!(_push_pull_condition_28891, glam_args)
                delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, delta, k, remaining, remaining_count, ) = kernel_0295a4eb2d8e4e878493e7bd8f541e80(frontier, G, remaining, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                frontier = glam_release!(frontier, glam_args)
            end
            _degree_28857 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
            frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_28865 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(degree, glam_args)
            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _condition_28865, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_680e65f01fbd444097616ee5bbaa9e89(remaining, degree, delta, k, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, remaining_count, _degree_28857, frontier, frontier_count, _condition_28865, finch_size(remaining, 0), finch_size(frontier, 0))
            delta = glam_release!(delta, glam_args)
            while _condition_28865[]
                _condition_28865 = glam_release!(_condition_28865, glam_args)
                _remaining_count_28856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                glam_release!(remaining_count, glam_args)
                (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_56769835205f45c6b4c35108d114ba13(remaining_count, frontier_count, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, _remaining_count_28856)
                frontier_count = glam_release!(frontier_count, glam_args)
                if _frontier_in_dense_28876[]
                    if _remaining_in_dense_28868[]
                        _remaining_in_dense_28868 = glam_release!(_remaining_in_dense_28868, glam_args)
                        _remaining_nnz_28871 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_28869 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_28870 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_to_sparse_28870, _remaining_use_dense_28869, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_bf0c88bc9b2f4acea921aa3f34860b28(remaining, _frontier_alt_28874, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_in_dense_28876, _remaining_alt_28866, G, decomp, degree, frontier, k, remaining_count, _remaining_nnz_28871, _remaining_use_dense_28869, _remaining_to_sparse_28870, finch_size(remaining, 0), finch_size(_frontier_alt_28874, 0))
                        _remaining_nnz_28871 = glam_release!(_remaining_nnz_28871, glam_args)
                        if _remaining_to_sparse_28870[]
                            _remaining_to_sparse_28870 = glam_release!(_remaining_to_sparse_28870, glam_args)
                            _remaining_alt_28866 = glam_release!(_remaining_alt_28866, glam_args)
                            _remaining_alt_28866 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_use_dense_28869, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_4327599768a34f369c5ea10dd5739a97(remaining, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_use_dense_28869, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_28866, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_28870 = glam_release!(_remaining_to_sparse_28870, glam_args)
                        end
                    else
                        _remaining_in_dense_28868 = glam_release!(_remaining_in_dense_28868, glam_args)
                        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_48056e31cc2b4e399408f28edd186b66(_remaining_alt_28866, _frontier_alt_28874, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_in_dense_28876, G, decomp, degree, frontier, k, remaining, remaining_count, finch_size(_frontier_alt_28874, 0))
                        _remaining_stored_28872 = glam_dimension_size(_remaining_alt_28866, 0)
                        _remaining_use_dense_28869 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_use_dense_28869, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_86dca2e8e9cc428d8188bf9de36196e5(_remaining_stored_28872, _remaining_alt_28866, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_28869)
                        _remaining_stored_28872 = glam_release!(_remaining_stored_28872, glam_args)
                        if _remaining_use_dense_28869[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_28866, 0), ))
                            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_use_dense_28869, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e7f60642fa45474ba7665598b4af0000(_remaining_alt_28866, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_use_dense_28869, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_28866, 0))
                        end
                    end
                else
                    if _remaining_in_dense_28868[]
                        _remaining_in_dense_28868 = glam_release!(_remaining_in_dense_28868, glam_args)
                        _remaining_nnz_28871 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_28869 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_28870 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_to_sparse_28870, _remaining_use_dense_28869, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_13e73f83c9bd41f7b24626ce92a3b7a0(remaining, frontier, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, G, decomp, degree, k, remaining_count, _remaining_nnz_28871, _remaining_use_dense_28869, _remaining_to_sparse_28870, finch_size(remaining, 0), finch_size(frontier, 0))
                        _remaining_nnz_28871 = glam_release!(_remaining_nnz_28871, glam_args)
                        if _remaining_to_sparse_28870[]
                            _remaining_to_sparse_28870 = glam_release!(_remaining_to_sparse_28870, glam_args)
                            _remaining_alt_28866 = glam_release!(_remaining_alt_28866, glam_args)
                            _remaining_alt_28866 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_use_dense_28869, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_4327599768a34f369c5ea10dd5739a97(remaining, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_use_dense_28869, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_28866, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_28870 = glam_release!(_remaining_to_sparse_28870, glam_args)
                        end
                    else
                        _remaining_in_dense_28868 = glam_release!(_remaining_in_dense_28868, glam_args)
                        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_deade0bc82ca438dac5b6d77aacff124(_remaining_alt_28866, frontier, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, G, decomp, degree, k, remaining, remaining_count, finch_size(frontier, 0))
                        _remaining_stored_28872 = glam_dimension_size(_remaining_alt_28866, 0)
                        _remaining_use_dense_28869 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_use_dense_28869, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_86dca2e8e9cc428d8188bf9de36196e5(_remaining_stored_28872, _remaining_alt_28866, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_28869)
                        _remaining_stored_28872 = glam_release!(_remaining_stored_28872, glam_args)
                        if _remaining_use_dense_28869[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_28866, 0), ))
                            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_use_dense_28869, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e7f60642fa45474ba7665598b4af0000(_remaining_alt_28866, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_use_dense_28869, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_28866, 0))
                        end
                    end
                end
                _remaining_in_dense_28868 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, _remaining_use_dense_28869, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_03b5c2ab95b54d21ae1e21f58323c6e3(_remaining_use_dense_28869, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_28868)
                if _remaining_use_dense_28869[]
                    _remaining_use_dense_28869 = glam_release!(_remaining_use_dense_28869, glam_args)
                    if _frontier_in_dense_28876[]
                        _push_pull_cost_28895 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_28896 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_28897 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _push_pull_condition_28897, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c00433920ccc4d3ea31be201d081eccd(_G_T_28885, remaining, _frontier_alt_28874, __G_T_28892_stored_28893, G, _G_stored_28888, __G_T_28885_stored_28887, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, decomp, degree, frontier, k, remaining_count, _push_pull_cost_28895, _push_pull_cost_28896, _push_pull_condition_28897)
                        _push_pull_cost_28895 = glam_release!(_push_pull_cost_28895, glam_args)
                        _push_pull_cost_28896 = glam_release!(_push_pull_cost_28896, glam_args)
                        if _push_pull_condition_28897[]
                            _push_pull_condition_28897 = glam_release!(_push_pull_condition_28897, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_28885, 0), ))
                            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_d889695391d849649bdc3ab748f47d58(_frontier_alt_28874, _G_T_28885, remaining, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_stored_28888, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_28874, 0), finch_size(_G_T_28885, 0))
                        else
                            _push_pull_condition_28897 = glam_release!(_push_pull_condition_28897, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_1c3bf7a2630e419e93f2857ebf38f202(_frontier_alt_28874, G, remaining, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_28874, 0), finch_size(G, 1))
                        end
                    else
                        _frontier_stored_28899 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_28902 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_28903 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_28904 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _push_pull_condition_28904, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_254298c7429347edba22ff7aa65a965c(_G_T_28885, remaining, _frontier_stored_28899, __G_T_28898_stored_28900, G, _G_stored_28888, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, decomp, degree, frontier, k, remaining_count, _push_pull_cost_28902, _push_pull_cost_28903, _push_pull_condition_28904)
                        _frontier_stored_28899 = glam_release!(_frontier_stored_28899, glam_args)
                        _push_pull_cost_28902 = glam_release!(_push_pull_cost_28902, glam_args)
                        _push_pull_cost_28903 = glam_release!(_push_pull_cost_28903, glam_args)
                        if _push_pull_condition_28904[]
                            _push_pull_condition_28904 = glam_release!(_push_pull_condition_28904, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_28885, 0), ))
                            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_d8467c1a3ea149cabb6d25c458355552(frontier, _G_T_28885, remaining, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_28885, 0))
                        else
                            _push_pull_condition_28904 = glam_release!(_push_pull_condition_28904, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_22d19a8282de406eb4312de1915c745b(frontier, G, remaining, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                        end
                    end
                    _degree_28857 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
                    (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _degree_28857, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_ff1d6e3d408548feaa00b6baa88c3c9b(remaining, degree, delta, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, frontier, k, remaining_count, _degree_28857, finch_size(remaining, 0), finch_size(_degree_28857, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_28876[]
                        _frontier_in_dense_28876 = glam_release!(_frontier_in_dense_28876, glam_args)
                        _frontier_alt_28874 = glam_release!(_frontier_alt_28874, glam_args)
                        _frontier_alt_28874 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(remaining, 0), ))
                        _frontier_nnz_28879 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_28877 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_28878 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_to_sparse_28878, _frontier_use_dense_28877, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_26d04c1379824f10a5a25281a76e2bfd(remaining, _degree_28857, k, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, remaining_count, _frontier_alt_28874, _frontier_nnz_28879, _frontier_use_dense_28877, _frontier_to_sparse_28878, finch_size(remaining, 0), finch_size(_frontier_alt_28874, 0))
                        _degree_28857 = glam_release!(_degree_28857, glam_args)
                        _frontier_nnz_28879 = glam_release!(_frontier_nnz_28879, glam_args)
                        if _frontier_to_sparse_28878[]
                            _frontier_to_sparse_28878 = glam_release!(_frontier_to_sparse_28878, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_28874, 0), ))
                            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_use_dense_28877, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1e5f8c05984346d2a98bd1215b5af9ed(_frontier_alt_28874, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_use_dense_28877, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_28874, 0))
                        else
                            _frontier_to_sparse_28878 = glam_release!(_frontier_to_sparse_28878, glam_args)
                        end
                    else
                        _frontier_in_dense_28876 = glam_release!(_frontier_in_dense_28876, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1aaddfbdc8e74e9b8c3b2439848dcdcf(remaining, _degree_28857, k, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, remaining_count, frontier, finch_size(remaining, 0))
                        _degree_28857 = glam_release!(_degree_28857, glam_args)
                        _frontier_stored_28880 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_28877 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_use_dense_28877, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8849b116c84246c6b5593b647315f614(_frontier_stored_28880, frontier, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_28877)
                        _frontier_stored_28880 = glam_release!(_frontier_stored_28880, glam_args)
                        if _frontier_use_dense_28877[]
                            _frontier_alt_28874 = glam_release!(_frontier_alt_28874, glam_args)
                            _frontier_alt_28874 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_use_dense_28877, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0d461772324145c183af32e1bceff2dc(frontier, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_use_dense_28877, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_28874, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_28876 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_b99105424c374782b5f10dc7749286c1(_frontier_use_dense_28877, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_28876)
                    _frontier_use_dense_28877 = glam_release!(_frontier_use_dense_28877, glam_args)
                else
                    _remaining_use_dense_28869 = glam_release!(_remaining_use_dense_28869, glam_args)
                    if _frontier_in_dense_28876[]
                        __remaining_alt_28866_stored_28906 = glam_dimension_size(_remaining_alt_28866, 0)
                        _push_pull_cost_28909 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_28910 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_28911 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _push_pull_condition_28911, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_6785519db2894385bc5a0d6185653d32(_G_T_28885, __remaining_alt_28866_stored_28906, _frontier_alt_28874, __G_T_28905_stored_28907, G, _G_stored_28888, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28912_stored_28915, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_28909, _push_pull_cost_28910, _push_pull_condition_28911)
                        __remaining_alt_28866_stored_28906 = glam_release!(__remaining_alt_28866_stored_28906, glam_args)
                        _push_pull_cost_28909 = glam_release!(_push_pull_cost_28909, glam_args)
                        _push_pull_cost_28910 = glam_release!(_push_pull_cost_28910, glam_args)
                        if _push_pull_condition_28911[]
                            _push_pull_condition_28911 = glam_release!(_push_pull_condition_28911, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_28885, 0), ))
                            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_7c966e57713b409db9989fc0323e77e7(_frontier_alt_28874, _G_T_28885, _remaining_alt_28866, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_stored_28888, _frontier_in_dense_28876, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_28874, 0), finch_size(_G_T_28885, 0))
                        else
                            _push_pull_condition_28911 = glam_release!(_push_pull_condition_28911, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_9e519fef5d6344339f215cbf615c4662(_frontier_alt_28874, G, _remaining_alt_28866, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_in_dense_28876, _remaining_in_dense_28868, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_28874, 0), finch_size(G, 1))
                        end
                    else
                        __remaining_alt_28866_stored_28913 = glam_dimension_size(_remaining_alt_28866, 0)
                        _frontier_stored_28914 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_28917 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_28918 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_28919 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _push_pull_condition_28919, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_39392ed5283849e883531b937cbec300(_G_T_28885, __remaining_alt_28866_stored_28913, _frontier_stored_28914, __G_T_28912_stored_28915, G, _G_stored_28888, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_28917, _push_pull_cost_28918, _push_pull_condition_28919)
                        __remaining_alt_28866_stored_28913 = glam_release!(__remaining_alt_28866_stored_28913, glam_args)
                        _frontier_stored_28914 = glam_release!(_frontier_stored_28914, glam_args)
                        _push_pull_cost_28917 = glam_release!(_push_pull_cost_28917, glam_args)
                        _push_pull_cost_28918 = glam_release!(_push_pull_cost_28918, glam_args)
                        if _push_pull_condition_28919[]
                            _push_pull_condition_28919 = glam_release!(_push_pull_condition_28919, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_28885, 0), ))
                            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_03d7e8fceb42447ba6b9f4f117b85a6f(frontier, _G_T_28885, _remaining_alt_28866, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_in_dense_28868, G, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_28885, 0))
                        else
                            _push_pull_condition_28919 = glam_release!(_push_pull_condition_28919, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_47ab5be85faf434488f074e5c46f453e(frontier, G, _remaining_alt_28866, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_in_dense_28868, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                        end
                    end
                    _degree_28857 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_remaining_alt_28866, 0), ))
                    (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _degree_28857, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9158defb084949d6a23a7cfae84ed746(_remaining_alt_28866, degree, delta, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_in_dense_28868, G, decomp, frontier, k, remaining, remaining_count, _degree_28857, finch_size(_remaining_alt_28866, 0), finch_size(_degree_28857, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_28876[]
                        _frontier_in_dense_28876 = glam_release!(_frontier_in_dense_28876, glam_args)
                        _frontier_alt_28874 = glam_release!(_frontier_alt_28874, glam_args)
                        _frontier_alt_28874 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_28866, 0), ))
                        _frontier_nnz_28883 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_28881 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_28882 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_to_sparse_28882, _frontier_use_dense_28881, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_7a5a0df5ce544ab393d8a19dd9e09a7b(_remaining_alt_28866, _degree_28857, k, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _remaining_in_dense_28868, G, decomp, degree, frontier, remaining, remaining_count, _frontier_alt_28874, _frontier_nnz_28883, _frontier_use_dense_28881, _frontier_to_sparse_28882, finch_size(_remaining_alt_28866, 0), finch_size(_frontier_alt_28874, 0))
                        _degree_28857 = glam_release!(_degree_28857, glam_args)
                        _frontier_nnz_28883 = glam_release!(_frontier_nnz_28883, glam_args)
                        if _frontier_to_sparse_28882[]
                            _frontier_to_sparse_28882 = glam_release!(_frontier_to_sparse_28882, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_28874, 0), ))
                            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_use_dense_28881, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1e5f8c05984346d2a98bd1215b5af9ed(_frontier_alt_28874, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_use_dense_28881, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_28874, 0))
                        else
                            _frontier_to_sparse_28882 = glam_release!(_frontier_to_sparse_28882, glam_args)
                        end
                    else
                        _frontier_in_dense_28876 = glam_release!(_frontier_in_dense_28876, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_remaining_alt_28866, 0), ))
                        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_dd33b063ad554c329a00422e5d66f0c8(_remaining_alt_28866, _degree_28857, k, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _remaining_in_dense_28868, G, decomp, degree, remaining, remaining_count, frontier, finch_size(_remaining_alt_28866, 0))
                        _degree_28857 = glam_release!(_degree_28857, glam_args)
                        _frontier_stored_28884 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_28881 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_use_dense_28881, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8849b116c84246c6b5593b647315f614(_frontier_stored_28884, frontier, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_28881)
                        _frontier_stored_28884 = glam_release!(_frontier_stored_28884, glam_args)
                        if _frontier_use_dense_28881[]
                            _frontier_alt_28874 = glam_release!(_frontier_alt_28874, glam_args)
                            _frontier_alt_28874 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_use_dense_28881, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0d461772324145c183af32e1bceff2dc(frontier, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_use_dense_28881, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_28874, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_28876 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_b99105424c374782b5f10dc7749286c1(_frontier_use_dense_28881, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_28876)
                    _frontier_use_dense_28881 = glam_release!(_frontier_use_dense_28881, glam_args)
                end
                if _frontier_in_dense_28876[]
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_00f9a20769414eda88540f1fa5f0f970(_frontier_alt_28874, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, frontier_count, finch_size(_frontier_alt_28874, 0))
                else
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_54c90ac2b2c44c27a7090e7bf2007f82(frontier, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, k, remaining, remaining_count, frontier_count, finch_size(frontier, 0))
                end
                _condition_28865 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _condition_28865, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_fe66438f19f94d00980de9344bbf55f3(frontier_count, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_alt_28874, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_dense_28868, G, decomp, degree, frontier, k, remaining, remaining_count, _condition_28865)
            end
            _condition_28865 = glam_release!(_condition_28865, glam_args)
            break
        end
        _condition_28865 = glam_release!(_condition_28865, glam_args)
        _remaining_in_alt_28873 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_in_dense_28876, _remaining_alt_28866, _remaining_in_alt_28873, G, decomp, degree, k, remaining, remaining_count, ) = kernel_1ba1f1d9daf84bc882a8b0c8dd7ea9c5(_remaining_in_dense_28868, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_in_dense_28876, _remaining_alt_28866, G, decomp, degree, k, remaining, remaining_count, _remaining_in_alt_28873)
        _frontier_alt_28874 = glam_release!(_frontier_alt_28874, glam_args)
        _remaining_in_dense_28868 = glam_release!(_remaining_in_dense_28868, glam_args)
        frontier = glam_release!(frontier, glam_args)
        frontier_count = glam_release!(frontier_count, glam_args)
        if _remaining_in_alt_28873[]
            _remaining_in_alt_28873 = glam_release!(_remaining_in_alt_28873, glam_args)
            remaining = glam_release!(remaining, glam_args)
            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_28866, 0), ))
            (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_in_dense_28876, G, decomp, degree, k, remaining, remaining_count, ) = kernel_e399e87e34834c11bc482db9e3656f71(_remaining_alt_28866, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _frontier_in_dense_28876, G, decomp, degree, k, remaining_count, remaining, finch_size(_remaining_alt_28866, 0))
            _remaining_alt_28866 = glam_release!(_remaining_alt_28866, glam_args)
        else
            _remaining_in_alt_28873 = glam_release!(_remaining_in_alt_28873, glam_args)
            _remaining_alt_28866 = glam_release!(_remaining_alt_28866, glam_args)
        end
        if _frontier_in_dense_28876[]
            _frontier_in_dense_28876 = glam_release!(_frontier_in_dense_28876, glam_args)
        else
            _frontier_in_dense_28876 = glam_release!(_frontier_in_dense_28876, glam_args)
        end
        _condition_28864 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, _condition_28864, G, decomp, degree, k, remaining, remaining_count, ) = kernel_634ca99a9934428cb67db36be6f1175a(remaining_count, __G_T_28885_stored_28887, __G_T_28892_stored_28893, __G_T_28898_stored_28900, __G_T_28905_stored_28907, __G_T_28912_stored_28915, _G_T_28885, _G_stored_28888, G, decomp, degree, k, remaining, _condition_28864)
    end
    _condition_28864 = glam_release!(_condition_28864, glam_args)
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
