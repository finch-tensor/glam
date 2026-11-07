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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#25334 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#25334, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_de85015b11aa40b8b876a78b04879820(v0,v1)
        v1[] := finch_size(v0,0)
        return v1,v0
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#25336 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#25336, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_52cc0b5e40ac43a7b2788b3b531170ac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v11)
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
# arguments: k :: FiberTensorFType(ElementLevelFType(fv=0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#25337 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#25349 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #condition#25337, #init_arg#25349, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = 1
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_db39948f1df148b58567064f6e0c3979(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        v0[] += 1
        v9 .= false
        for v21 = 1:v13
            if !isequal(isequal(v1[v21],v0[]),false)
                v9[v21] <<Finch.initwrite(false)>>= isequal(v1[v21],v0[])
            end
        end
        v10 .= 0
        for v22 = 1:v20
            v10[] += v9[v22]
        end
        for v23 = 1:v14
            if v2[v23]
                v3[v23] := v0[]
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        v12[] := finch_size(v2,0)
        return v4,v5,v6,v11,v12,v7,v3,v1,v9,v10,v0,v2,v8
    end
end)

# block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#25337 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#25358 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #condition#25337, #init_arg#25358, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_5c039f526db74431a1563314a12ac13e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := true
        v14[] := finch_size(v0,0)
        return v1,v2,v3,v4,v14,v5,v13,v6,v7,v8,v0,v9,v10,v11,v12
    end
end)

# block kernel 4
# arguments: ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#25337 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #condition#25337, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2afe752a1e8d4aac969ce383ee08d7a7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := false
        return v0,v1,v2,v3,v4,v15,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 5
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_count#25328 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_8f3b53eb95df4100a5bcde944e7bcc23(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 6
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#25352 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#25351 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_use_dense#25351, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_17c22dab39364cd6995c7c336164f29b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min(finch_size(v0,0),finch_size(v0,0))
        v14[] := (v13[] > (0.1 * finch_size(v0,0)))
        return v1,v2,v3,v4,v5,v6,v14,v7,v8,v9,v10,v11,v0,v12
    end
end)

# block kernel 7
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_use_dense#25351 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_use_dense#25351, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = 1
    Finch.@finch_kernel function kernel_6886279e3f854de486616954c2dc7b6a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        for v24 = 1:v15
            v0[v24] &= !(v1[v24])
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13
    end
end)

# block kernel 8
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_39b2b8631d66421e9a07adc8369187e9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v23 = 1:v13
            if !isequal(Finch.and(v0[v23],!(v1[v23])),false)
                v12[v23] <<Finch.initwrite(false)>>= Finch.and(v0[v23],!(v1[v23]))
            end
        end
        return v2,v3,v4,v1,v5,v12,v6,v7,v8,v9,v10,v0,v11
    end
end)

# block kernel 9
# arguments: #remaining_stored#25353 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#25351 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_use_dense#25351, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a2f5e98397c042a98d9470d58de69210(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v1,v14,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 10
# arguments: #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#25351 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_use_dense#25351, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_910469088b314cc6a3fc488c045da93c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v24 = 1:v14
            v13[v24] <<Finch.initwrite(false)>>= v0[v24]
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v13,v12
    end
end)

# block kernel 11
# arguments: #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#25354 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#25351 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_use_dense#25351, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7ee0acc025d04d9ba8203e81f8c20937(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min(finch_size(v0,0),finch_size(v1,0))
        v14[] := (v13[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v0,v14,v7,v8,v9,v10,v11,v1,v12
    end
end)

# block kernel 12
# arguments: #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#25351 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_use_dense#25351, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_47e9bf71e3764ab1b894adee2a326e11(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v24 = 1:v14
            v13[v24] <<Finch.initwrite(false)>>= Finch.and(v0[v24],!(v1[v24]))
        end
        return v2,v3,v4,v1,v5,v0,v6,v7,v8,v9,v10,v11,v13,v12
    end
end)

# block kernel 13
# arguments: #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = 1
    Finch.@finch_kernel function kernel_10e30430d0f3494f861c2e1500892897(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        for v23 = 1:v14
            v0[v23] &= !(v1[v23])
        end
        return v2,v3,v4,v1,v5,v0,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 14
# arguments: #remaining_stored#25355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#25351 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_use_dense#25351, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_a2f5e98397c042a98d9470d58de69210

# block kernel 15
# arguments: #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#25351 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_use_dense#25351, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_910469088b314cc6a3fc488c045da93c

# block kernel 16
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#25352 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#25351 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_use_dense#25351, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_17c22dab39364cd6995c7c336164f29b

# block kernel 17
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_use_dense#25351 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_use_dense#25351, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = 1
    Finch.@finch_kernel function kernel_971c2f4c536b4b2da0136123d821fa03(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        for v24 = 1:v15
            v0[v24] &= !(v1[v24])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v0,v13
    end
end)

# block kernel 18
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_00c7f6e0b9c54689b0dce8e81b306ca5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v23 = 1:v13
            if !isequal(Finch.and(v0[v23],!(v1[v23])),false)
                v12[v23] <<Finch.initwrite(false)>>= Finch.and(v0[v23],!(v1[v23]))
            end
        end
        return v2,v3,v4,v5,v6,v12,v7,v8,v9,v1,v10,v0,v11
    end
end)

# block kernel 19
# arguments: #remaining_stored#25353 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#25351 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_use_dense#25351, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_a2f5e98397c042a98d9470d58de69210

# block kernel 20
# arguments: #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#25351 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_use_dense#25351, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_910469088b314cc6a3fc488c045da93c

# block kernel 21
# arguments: #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#25354 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#25351 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_use_dense#25351, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_7ee0acc025d04d9ba8203e81f8c20937

# block kernel 22
# arguments: #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#25351 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_use_dense#25351, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_413b833f7d1d481a9a2e3fb010fafc0d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v24 = 1:v14
            v13[v24] <<Finch.initwrite(false)>>= Finch.and(v0[v24],!(v1[v24]))
        end
        return v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v1,v11,v13,v12
    end
end)

# block kernel 23
# arguments: #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = 1
    Finch.@finch_kernel function kernel_bfe2306f0d9f41c9b8d6e472545ab63b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        for v23 = 1:v14
            v0[v23] &= !(v1[v23])
        end
        return v2,v3,v4,v5,v6,v0,v7,v8,v9,v1,v10,v11,v12
    end
end)

# block kernel 24
# arguments: #remaining_stored#25355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#25351 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_use_dense#25351, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_a2f5e98397c042a98d9470d58de69210

# block kernel 25
# arguments: #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#25351 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_use_dense#25351, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_910469088b314cc6a3fc488c045da93c

# block kernel 26
# arguments: #remaining_use_dense#25351 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_in_dense#25350, #remaining_use_dense#25351, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ad881f4bd4724dd38caeed0e4620bfe9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v14,v0,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 27
# arguments: #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_stored#25341 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#25342 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#25345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#25346 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#25347 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #push_pull_condition#25347, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_70e9e7bc31344bbaa1228bdcd78b3510(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15[] := (max(min(finch_size(v0,0),v1[]),1) * max(min(v2[],v3[]),1))
        v16[] := (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v17[] := (v15[] <= v16[])
        return v3,v0,v5,v6,v17,v7,v8,v4,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 28
# arguments: #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_79532356a9244589ad18f4e7a8c74075(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0
        for v25 = 1:v15
            if !isequal(v2[v25],false)
                for v26 = 1:v14
                    v13[v25] += Finch.and(Finch.and(v0[v26],v1[v26,v25]),v2[v25])
                end
            end
        end
        return v3,v1,v4,v0,v5,v6,v7,v8,v9,v13,v10,v11,v2,v12
    end
end)

# block kernel 29
# arguments: #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_a1dce31b2e7d4ee2843aec58295872cd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= 0
        for v25 = 1:v14
            if !isequal(v0[v25],false)
                for v26 = 1:v16
                    v13[v26] += Finch.and(Finch.and(v0[v25],v1[v26,v25]),v2[v26])
                end
            end
        end
        return v3,v4,v5,v0,v6,v7,v1,v8,v9,v13,v10,v11,v2,v12
    end
end)

# block kernel 30
# arguments: #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_stored#25341 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#25342 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#25345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#25346 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#25347 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #push_pull_condition#25347, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_70e9e7bc31344bbaa1228bdcd78b3510

# block kernel 31
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_f84f6a6675124e60afd7c6eb45297193(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0
        for v25 = 1:v15
            if !isequal(v2[v25],false)
                for v26 = 1:v14
                    v13[v25] += Finch.and(Finch.and(v0[Finch.follow(v26)],v1[v26,v25]),v2[v25])
                end
            end
        end
        return v3,v1,v4,v5,v6,v7,v8,v9,v10,v13,v0,v11,v2,v12
    end
end)

# block kernel 32
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_8ca1eb9581a54f43b8ebe014a2f6047e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= 0
        for v25 = 1:v14
            if !isequal(v0[v25],false)
                for v26 = 1:v16
                    v13[v26] += Finch.and(Finch.and(v0[v25],v1[v26,v25]),v2[v26])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v1,v9,v10,v13,v0,v11,v2,v12
    end
end)

# block kernel 33
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#25329 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #semiring_operand#25338 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #remaining_alt#25348, #remaining_in_dense#25350, #semiring_operand#25338, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v16 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_2c7b2d63a1b444e59e2a4ed3e0c55038(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v27)
        v14 .= 0
        for v29 = 1:v16
            v14[v29] <<Finch.initwrite(0)>>= ifelse(v0[v29],(v1[v29] - v2[v29]),0)
        end
        for v30 = 1:v27
            v15[v30] := (v14[v30] <= v3[])
        end
        return v4,v5,v6,v7,v8,v9,v15,v10,v11,v14,v12,v3,v0,v13
    end
end)

# block kernel 34
# arguments: #semiring_operand#25338 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), #remaining_stored#25361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_est#25362 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#25360 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_use_dense#25360, #remaining_alt#25348, #remaining_in_dense#25350, #semiring_operand#25338, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_559f4aed959e447891e34463fc198996(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(max(min(finch_size(v0,0),v1[]),1),finch_size(v2,0))
        v16[] := (v15[] > (0.1 * finch_size(v2,0)))
        return v3,v4,v5,v2,v16,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 35
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #semiring_operand#25338 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#25360 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_use_dense#25360, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_3bdb1874cf964085ad6515db1397d65f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v26 = 1:v15
            v14[v26] <<Finch.initwrite(false)>>= Finch.and(v0[v26],v1[v26])
        end
        return v2,v3,v4,v14,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13
    end
end)

# block kernel 36
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #semiring_operand#25338 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_c39a3247ad324ba69300465f6004b765(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v25 = 1:v14
            if !isequal(Finch.and(v0[v25],v1[v25]),false)
                v13[v25] <<Finch.initwrite(false)>>= Finch.and(v0[v25],v1[v25])
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v13,v11,v0,v12
    end
end)

# block kernel 37
# arguments: #frontier_stored#25363 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#25360 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_use_dense#25360, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cd0ce821851543cbaea0e8713b65e32a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v14,v6,v7,v8,v9,v10,v1,v11,v12,v13
    end
end)

# block kernel 38
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#25360 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_use_dense#25360, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_d470ec3e07184089a54b4dbc9bb81e4b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v24 = 1:v14
            v13[v24] <<Finch.initwrite(false)>>= v0[v24]
        end
        return v1,v2,v3,v13,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12
    end
end)

# block kernel 39
# arguments: #frontier_use_dense#25360 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5e8cca76eff94f30beaec292b7ff54fe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v14,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 40
# arguments: #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_stored#25341 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#25342 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#25345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#25346 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#25347 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #push_pull_condition#25347, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_70e9e7bc31344bbaa1228bdcd78b3510

# block kernel 41
# arguments: #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_59bb8a777e65400d87ee43ef08581686(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0
        for v25 = 1:v15
            if !isequal(v2[v25],false)
                for v26 = 1:v14
                    v13[v25] += Finch.and(Finch.and(v0[v26],v1[v26,v25]),v2[v25])
                end
            end
        end
        return v3,v1,v4,v0,v2,v5,v6,v7,v8,v13,v9,v10,v11,v12
    end
end)

# block kernel 42
# arguments: #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_3be25b838c6848da91193505b0047978(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= 0
        for v25 = 1:v14
            if !isequal(v0[v25],false)
                for v26 = 1:v16
                    v13[v26] += Finch.and(Finch.and(v0[v25],v1[v26,v25]),v2[Finch.follow(v26)])
                end
            end
        end
        return v3,v4,v5,v0,v2,v6,v1,v7,v8,v13,v9,v10,v11,v12
    end
end)

# block kernel 43
# arguments: #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_stored#25341 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#25342 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#25345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#25346 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#25347 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #push_pull_condition#25347, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_70e9e7bc31344bbaa1228bdcd78b3510

# block kernel 44
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_6c71da17a696432d8d06747adebb69e3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0
        for v25 = 1:v15
            if !isequal(v2[v25],false)
                for v26 = 1:v14
                    v13[v25] += Finch.and(Finch.and(v0[Finch.follow(v26)],v1[v26,v25]),v2[v25])
                end
            end
        end
        return v3,v1,v4,v5,v2,v6,v7,v8,v9,v13,v0,v10,v11,v12
    end
end)

# block kernel 45
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_ffa33f9bb8094cafb0af97076908b39c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= 0
        for v25 = 1:v14
            if !isequal(v0[v25],false)
                for v26 = 1:v16
                    v13[v26] += Finch.and(Finch.and(v0[v25],v1[v26,v25]),v2[Finch.follow(v26)])
                end
            end
        end
        return v3,v4,v5,v6,v2,v7,v1,v8,v9,v13,v0,v10,v11,v12
    end
end)

# block kernel 46
# arguments: #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#25329 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #semiring_operand#25338 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #remaining_alt#25348, #remaining_in_dense#25350, #semiring_operand#25338, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v16 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_e213043296c94062b54bf5447e90a1d3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v27)
        v14 .= 0
        for v29 = 1:v16
            v14[v29] <<Finch.initwrite(0)>>= ifelse(v0[v29],(v1[v29] - v2[v29]),0)
        end
        for v30 = 1:v27
            v15[v30] := (v14[v30] <= v3[])
        end
        return v4,v5,v6,v7,v0,v8,v15,v9,v10,v14,v11,v3,v12,v13
    end
end)

# block kernel 47
# arguments: #semiring_operand#25338 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), ##remaining_alt#25348_stored#25365 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_est#25366 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#25364 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_use_dense#25364, #remaining_alt#25348, #remaining_in_dense#25350, #semiring_operand#25338, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_559f4aed959e447891e34463fc198996

# block kernel 48
# arguments: #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #semiring_operand#25338 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#25364 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_use_dense#25364, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_45fceec8ed864f2e96363a98aec598cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v26 = 1:v15
            v14[v26] <<Finch.initwrite(false)>>= Finch.and(v0[v26],v1[v26])
        end
        return v2,v3,v4,v14,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 49
# arguments: #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #semiring_operand#25338 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_c3cb8ee294f94c6aaa0077766fdaa8c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v25 = 1:v14
            if !isequal(Finch.and(v0[v25],v1[v25]),false)
                v13[v25] <<Finch.initwrite(false)>>= Finch.and(v0[v25],v1[v25])
            end
        end
        return v2,v3,v4,v5,v0,v6,v7,v8,v9,v13,v10,v11,v12
    end
end)

# block kernel 50
# arguments: #frontier_stored#25367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#25364 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_use_dense#25364, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_cd0ce821851543cbaea0e8713b65e32a

# block kernel 51
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#25364 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_use_dense#25364, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_d470ec3e07184089a54b4dbc9bb81e4b

# block kernel 52
# arguments: #frontier_use_dense#25364 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_5e8cca76eff94f30beaec292b7ff54fe

# block kernel 53
# arguments: #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = 1
    Finch.@finch_kernel function kernel_19c1fa7420894079815a64fcdb3af532(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= 0
        for v25 = 1:v15
            v14[] += v0[v25]
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10,v14,v11,v12,v13
    end
end)

# block kernel 54
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = 1
    Finch.@finch_kernel function kernel_79d0e7af83044fa9a400cdcdb953708f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= 0
        for v25 = 1:v15
            v14[] += v0[v25]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v14,v11,v12,v13
    end
end)

# block kernel 55
# arguments: frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25357 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#25337 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #condition#25337, #frontier_alt#25357, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_in_dense#25350, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_acf6092a3d9f482f89beef62ce0416c1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v14
    end
end)

# block kernel 56
# arguments: #remaining_in_dense#25350 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_alt#25356 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_in_dense#25359, #remaining_alt#25348, #remaining_in_alt#25356, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8f5d2bd7f85447cca0a3ce0368c67d87(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 57
# arguments: #remaining_alt#25348 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#25359 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #frontier_in_dense#25359, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = 1
    Finch.@finch_kernel function kernel_66158f8785e94970a1722d87de636478(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            v10[v19] <<Finch.initwrite(false)>>= v0[v19]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v10,v9
    end
end)

# block kernel 58
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#25340_stored#25343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#25336 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25340_stored#25343, #G_T#25340, #G_stored#25344, #condition#25336, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_14c4d9c983e246b3bf47760e624f181e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v9,v4,v5,v6,v7,v8,v0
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
glam_alloc_7(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))

function kcore_all(G)
    local _init_arg_25334, decomp, degree, remaining, remaining_count, k, _condition_25336, _G_T_25340, _G_stored_25344, __G_T_25340_stored_25343, frontier, frontier_count, _condition_25337, _init_arg_25349, _remaining_alt_25348, _remaining_in_dense_25350, _init_arg_25358, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_count_25328, _remaining_est_25352, _remaining_use_dense_25351, _remaining_stored_25353, _remaining_est_25354, _remaining_stored_25355, _remaining_stored_25341, _frontier_stored_25342, _push_pull_cost_25345, _push_pull_cost_25346, _push_pull_condition_25347, delta, _degree_25329, _semiring_operand_25338, _remaining_stored_25361, _frontier_est_25362, _frontier_use_dense_25360, _frontier_stored_25363, __remaining_alt_25348_stored_25365, _frontier_est_25366, _frontier_use_dense_25364, _frontier_stored_25367, _remaining_in_alt_25356
    glam_args = (G, )
    _init_arg_25334 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_25334, G, ) = kernel_de85015b11aa40b8b876a78b04879820(G, _init_arg_25334)
    decomp = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_25334[]))), Int(_init_arg_25334[])))
    _init_arg_25334 = glam_release!(_init_arg_25334, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    k = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_25336 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_25336, G, decomp, degree, k, remaining, remaining_count, ) = kernel_52cc0b5e40ac43a7b2788b3b531170ac(G, decomp, degree, remaining, remaining_count, k, _condition_25336, finch_size(G, 0), finch_size(G, 1), finch_size(degree, 0), finch_size(remaining, 0))
    _G_T_25340 = glam_transpose(G, (1, 0,))
    _G_stored_25344 = glam_dimension_size(G, 1)
    __G_T_25340_stored_25343 = glam_dimension_size(_G_T_25340, 1)
    while _condition_25336[]
        _condition_25336 = glam_release!(_condition_25336, glam_args)
        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(degree, 0), ))
        frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_25337 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_25349 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _condition_25337, _init_arg_25349, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_db39948f1df148b58567064f6e0c3979(k, degree, remaining, decomp, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, G, remaining_count, frontier, frontier_count, _condition_25337, _init_arg_25349, finch_size(degree, 0), finch_size(remaining, 0), finch_size(frontier, 0))
        _remaining_alt_25348 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_25349[]))), Int(_init_arg_25349[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_25349[])), Finch.PlusOneVector(Int64[])))
        _init_arg_25349 = glam_release!(_init_arg_25349, glam_args)
        _remaining_in_dense_25350 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_25358 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _condition_25337, _init_arg_25358, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_5c039f526db74431a1563314a12ac13e(frontier, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _condition_25337, _remaining_alt_25348, G, decomp, degree, frontier_count, k, remaining, remaining_count, _remaining_in_dense_25350, _init_arg_25358)
        _frontier_alt_25357 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_25358[]))), Int(_init_arg_25358[])))
        _init_arg_25358 = glam_release!(_init_arg_25358, glam_args)
        _frontier_in_dense_25359 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _condition_25337, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_2afe752a1e8d4aac969ce383ee08d7a7(__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _condition_25337, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, _frontier_in_dense_25359)
        while _condition_25337[]
            _condition_25337 = glam_release!(_condition_25337, glam_args)
            _remaining_count_25328 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            glam_release!(remaining_count, glam_args)
            (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8f3b53eb95df4100a5bcde944e7bcc23(remaining_count, frontier_count, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, _remaining_count_25328)
            frontier_count = glam_release!(frontier_count, glam_args)
            if _frontier_in_dense_25359[]
                if _remaining_in_dense_25350[]
                    _remaining_in_dense_25350 = glam_release!(_remaining_in_dense_25350, glam_args)
                    _remaining_est_25352 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _remaining_use_dense_25351 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_17c22dab39364cd6995c7c336164f29b(remaining, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, G, decomp, degree, frontier, k, remaining_count, _remaining_est_25352, _remaining_use_dense_25351)
                    _remaining_est_25352 = glam_release!(_remaining_est_25352, glam_args)
                    if _remaining_use_dense_25351[]
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_6886279e3f854de486616954c2dc7b6a(remaining, _frontier_alt_25357, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining_count, finch_size(_frontier_alt_25357, 0))
                    else
                        _remaining_alt_25348 = glam_release!(_remaining_alt_25348, glam_args)
                        _remaining_alt_25348 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_39b2b8631d66421e9a07adc8369187e9(remaining, _frontier_alt_25357, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_in_dense_25359, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_25348, finch_size(remaining, 0))
                        _remaining_use_dense_25351 = glam_release!(_remaining_use_dense_25351, glam_args)
                        _remaining_stored_25353 = glam_dimension_size(_remaining_alt_25348, 0)
                        _remaining_use_dense_25351 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a2f5e98397c042a98d9470d58de69210(_remaining_stored_25353, _remaining_alt_25348, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_25351)
                        _remaining_stored_25353 = glam_release!(_remaining_stored_25353, glam_args)
                        if _remaining_use_dense_25351[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_25348, 0), ))
                            (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_910469088b314cc6a3fc488c045da93c(_remaining_alt_25348, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_25348, 0))
                        end
                    end
                else
                    _remaining_in_dense_25350 = glam_release!(_remaining_in_dense_25350, glam_args)
                    _remaining_est_25354 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _remaining_use_dense_25351 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_7ee0acc025d04d9ba8203e81f8c20937(_remaining_alt_25348, remaining, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, G, decomp, degree, frontier, k, remaining_count, _remaining_est_25354, _remaining_use_dense_25351)
                    _remaining_est_25354 = glam_release!(_remaining_est_25354, glam_args)
                    if _remaining_use_dense_25351[]
                        remaining = glam_release!(remaining, glam_args)
                        remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_25348, 0), ))
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_47e9bf71e3764ab1b894adee2a326e11(_remaining_alt_25348, _frontier_alt_25357, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_in_dense_25359, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_25348, 0))
                    else
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_10e30430d0f3494f861c2e1500892897(_remaining_alt_25348, _frontier_alt_25357, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_in_dense_25359, G, decomp, degree, frontier, k, remaining, remaining_count, finch_size(_frontier_alt_25357, 0))
                        _remaining_use_dense_25351 = glam_release!(_remaining_use_dense_25351, glam_args)
                        _remaining_stored_25355 = glam_dimension_size(_remaining_alt_25348, 0)
                        _remaining_use_dense_25351 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a2f5e98397c042a98d9470d58de69210(_remaining_stored_25355, _remaining_alt_25348, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_25351)
                        _remaining_stored_25355 = glam_release!(_remaining_stored_25355, glam_args)
                        if _remaining_use_dense_25351[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_25348, 0), ))
                            (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_910469088b314cc6a3fc488c045da93c(_remaining_alt_25348, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_25348, 0))
                        end
                    end
                end
            else
                if _remaining_in_dense_25350[]
                    _remaining_in_dense_25350 = glam_release!(_remaining_in_dense_25350, glam_args)
                    _remaining_est_25352 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _remaining_use_dense_25351 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_17c22dab39364cd6995c7c336164f29b(remaining, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, G, decomp, degree, frontier, k, remaining_count, _remaining_est_25352, _remaining_use_dense_25351)
                    _remaining_est_25352 = glam_release!(_remaining_est_25352, glam_args)
                    if _remaining_use_dense_25351[]
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_971c2f4c536b4b2da0136123d821fa03(remaining, frontier, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_use_dense_25351, G, decomp, degree, k, remaining_count, finch_size(frontier, 0))
                    else
                        _remaining_alt_25348 = glam_release!(_remaining_alt_25348, glam_args)
                        _remaining_alt_25348 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_00c7f6e0b9c54689b0dce8e81b306ca5(remaining, frontier, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, G, decomp, degree, k, remaining_count, _remaining_alt_25348, finch_size(remaining, 0))
                        _remaining_use_dense_25351 = glam_release!(_remaining_use_dense_25351, glam_args)
                        _remaining_stored_25353 = glam_dimension_size(_remaining_alt_25348, 0)
                        _remaining_use_dense_25351 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a2f5e98397c042a98d9470d58de69210(_remaining_stored_25353, _remaining_alt_25348, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_25351)
                        _remaining_stored_25353 = glam_release!(_remaining_stored_25353, glam_args)
                        if _remaining_use_dense_25351[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_25348, 0), ))
                            (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_910469088b314cc6a3fc488c045da93c(_remaining_alt_25348, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_25348, 0))
                        end
                    end
                else
                    _remaining_in_dense_25350 = glam_release!(_remaining_in_dense_25350, glam_args)
                    _remaining_est_25354 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _remaining_use_dense_25351 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_7ee0acc025d04d9ba8203e81f8c20937(_remaining_alt_25348, remaining, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, G, decomp, degree, frontier, k, remaining_count, _remaining_est_25354, _remaining_use_dense_25351)
                    _remaining_est_25354 = glam_release!(_remaining_est_25354, glam_args)
                    if _remaining_use_dense_25351[]
                        remaining = glam_release!(remaining, glam_args)
                        remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_25348, 0), ))
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_413b833f7d1d481a9a2e3fb010fafc0d(_remaining_alt_25348, frontier, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_use_dense_25351, G, decomp, degree, k, remaining_count, remaining, finch_size(_remaining_alt_25348, 0))
                    else
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_bfe2306f0d9f41c9b8d6e472545ab63b(_remaining_alt_25348, frontier, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, G, decomp, degree, k, remaining, remaining_count, finch_size(frontier, 0))
                        _remaining_use_dense_25351 = glam_release!(_remaining_use_dense_25351, glam_args)
                        _remaining_stored_25355 = glam_dimension_size(_remaining_alt_25348, 0)
                        _remaining_use_dense_25351 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a2f5e98397c042a98d9470d58de69210(_remaining_stored_25355, _remaining_alt_25348, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_25351)
                        _remaining_stored_25355 = glam_release!(_remaining_stored_25355, glam_args)
                        if _remaining_use_dense_25351[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_25348, 0), ))
                            (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_910469088b314cc6a3fc488c045da93c(_remaining_alt_25348, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_25348, 0))
                        end
                    end
                end
            end
            _remaining_in_dense_25350 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_in_dense_25350, _remaining_use_dense_25351, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_ad881f4bd4724dd38caeed0e4620bfe9(_remaining_use_dense_25351, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_25350)
            if _remaining_use_dense_25351[]
                _remaining_use_dense_25351 = glam_release!(_remaining_use_dense_25351, glam_args)
                _remaining_stored_25341 = glam_dimension_size(remaining, 0)
                if _frontier_in_dense_25359[]
                    _frontier_in_dense_25359 = glam_release!(_frontier_in_dense_25359, glam_args)
                    _frontier_stored_25342 = glam_dimension_size(_frontier_alt_25357, 0)
                    _push_pull_cost_25345 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _push_pull_cost_25346 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _push_pull_condition_25347 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _push_pull_condition_25347, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_70e9e7bc31344bbaa1228bdcd78b3510(_G_T_25340, _remaining_stored_25341, _frontier_stored_25342, __G_T_25340_stored_25343, G, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_25345, _push_pull_cost_25346, _push_pull_condition_25347)
                    _frontier_stored_25342 = glam_release!(_frontier_stored_25342, glam_args)
                    _push_pull_cost_25345 = glam_release!(_push_pull_cost_25345, glam_args)
                    _push_pull_cost_25346 = glam_release!(_push_pull_cost_25346, glam_args)
                    _remaining_stored_25341 = glam_release!(_remaining_stored_25341, glam_args)
                    if _push_pull_condition_25347[]
                        _push_pull_condition_25347 = glam_release!(_push_pull_condition_25347, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_25340, 0), ))
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_79532356a9244589ad18f4e7a8c74075(_frontier_alt_25357, _G_T_25340, remaining, __G_T_25340_stored_25343, _G_stored_25344, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_25357, 0), finch_size(_G_T_25340, 0))
                    else
                        _push_pull_condition_25347 = glam_release!(_push_pull_condition_25347, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_a1dce31b2e7d4ee2843aec58295872cd(_frontier_alt_25357, G, remaining, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _remaining_alt_25348, _remaining_in_dense_25350, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_25357, 0), finch_size(G, 1))
                    end
                else
                    _frontier_in_dense_25359 = glam_release!(_frontier_in_dense_25359, glam_args)
                    _frontier_stored_25342 = glam_dimension_size(frontier, 0)
                    _push_pull_cost_25345 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _push_pull_cost_25346 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _push_pull_condition_25347 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _push_pull_condition_25347, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_70e9e7bc31344bbaa1228bdcd78b3510(_G_T_25340, _remaining_stored_25341, _frontier_stored_25342, __G_T_25340_stored_25343, G, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_25345, _push_pull_cost_25346, _push_pull_condition_25347)
                    _frontier_stored_25342 = glam_release!(_frontier_stored_25342, glam_args)
                    _push_pull_cost_25345 = glam_release!(_push_pull_cost_25345, glam_args)
                    _push_pull_cost_25346 = glam_release!(_push_pull_cost_25346, glam_args)
                    _remaining_stored_25341 = glam_release!(_remaining_stored_25341, glam_args)
                    if _push_pull_condition_25347[]
                        _push_pull_condition_25347 = glam_release!(_push_pull_condition_25347, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_25340, 0), ))
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_f84f6a6675124e60afd7c6eb45297193(frontier, _G_T_25340, remaining, __G_T_25340_stored_25343, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_25340, 0))
                    else
                        _push_pull_condition_25347 = glam_release!(_push_pull_condition_25347, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_8ca1eb9581a54f43b8ebe014a2f6047e(frontier, G, remaining, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                    end
                end
                _degree_25329 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
                _semiring_operand_25338 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(remaining, 0), ))
                glam_release!(degree, glam_args)
                (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, _semiring_operand_25338, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_2c7b2d63a1b444e59e2a4ed3e0c55038(remaining, degree, delta, k, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, frontier, remaining_count, _degree_25329, _semiring_operand_25338, finch_size(remaining, 0), finch_size(_degree_25329, 0))
                delta = glam_release!(delta, glam_args)
                _remaining_stored_25361 = glam_dimension_size(remaining, 0)
                _frontier_est_25362 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _frontier_use_dense_25360 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_use_dense_25360, _remaining_alt_25348, _remaining_in_dense_25350, _semiring_operand_25338, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_559f4aed959e447891e34463fc198996(_semiring_operand_25338, _remaining_stored_25361, _frontier_alt_25357, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_est_25362, _frontier_use_dense_25360)
                _frontier_est_25362 = glam_release!(_frontier_est_25362, glam_args)
                _remaining_stored_25361 = glam_release!(_remaining_stored_25361, glam_args)
                if _frontier_use_dense_25360[]
                    _frontier_alt_25357 = glam_release!(_frontier_alt_25357, glam_args)
                    _frontier_alt_25357 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(remaining, 0), ))
                    (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_use_dense_25360, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_3bdb1874cf964085ad6515db1397d65f(remaining, _semiring_operand_25338, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_use_dense_25360, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining_count, _frontier_alt_25357, finch_size(remaining, 0))
                    _semiring_operand_25338 = glam_release!(_semiring_operand_25338, glam_args)
                else
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                    (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c39a3247ad324ba69300465f6004b765(remaining, _semiring_operand_25338, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, k, remaining_count, frontier, finch_size(remaining, 0))
                    _frontier_use_dense_25360 = glam_release!(_frontier_use_dense_25360, glam_args)
                    _semiring_operand_25338 = glam_release!(_semiring_operand_25338, glam_args)
                    _frontier_stored_25363 = glam_dimension_size(frontier, 0)
                    _frontier_use_dense_25360 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_use_dense_25360, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_cd0ce821851543cbaea0e8713b65e32a(_frontier_stored_25363, frontier, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_25360)
                    _frontier_stored_25363 = glam_release!(_frontier_stored_25363, glam_args)
                    if _frontier_use_dense_25360[]
                        _frontier_alt_25357 = glam_release!(_frontier_alt_25357, glam_args)
                        _frontier_alt_25357 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_use_dense_25360, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_d470ec3e07184089a54b4dbc9bb81e4b(frontier, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_use_dense_25360, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_25357, finch_size(frontier, 0))
                    end
                end
                _frontier_in_dense_25359 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_5e8cca76eff94f30beaec292b7ff54fe(_frontier_use_dense_25360, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_25359)
                _frontier_use_dense_25360 = glam_release!(_frontier_use_dense_25360, glam_args)
            else
                _remaining_use_dense_25351 = glam_release!(_remaining_use_dense_25351, glam_args)
                _remaining_stored_25341 = glam_dimension_size(_remaining_alt_25348, 0)
                if _frontier_in_dense_25359[]
                    _frontier_in_dense_25359 = glam_release!(_frontier_in_dense_25359, glam_args)
                    _frontier_stored_25342 = glam_dimension_size(_frontier_alt_25357, 0)
                    _push_pull_cost_25345 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _push_pull_cost_25346 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _push_pull_condition_25347 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _push_pull_condition_25347, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_70e9e7bc31344bbaa1228bdcd78b3510(_G_T_25340, _remaining_stored_25341, _frontier_stored_25342, __G_T_25340_stored_25343, G, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_25345, _push_pull_cost_25346, _push_pull_condition_25347)
                    _frontier_stored_25342 = glam_release!(_frontier_stored_25342, glam_args)
                    _push_pull_cost_25345 = glam_release!(_push_pull_cost_25345, glam_args)
                    _push_pull_cost_25346 = glam_release!(_push_pull_cost_25346, glam_args)
                    _remaining_stored_25341 = glam_release!(_remaining_stored_25341, glam_args)
                    if _push_pull_condition_25347[]
                        _push_pull_condition_25347 = glam_release!(_push_pull_condition_25347, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_25340, 0), ))
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_59bb8a777e65400d87ee43ef08581686(_frontier_alt_25357, _G_T_25340, _remaining_alt_25348, __G_T_25340_stored_25343, _G_stored_25344, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_25357, 0), finch_size(_G_T_25340, 0))
                    else
                        _push_pull_condition_25347 = glam_release!(_push_pull_condition_25347, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_3be25b838c6848da91193505b0047978(_frontier_alt_25357, G, _remaining_alt_25348, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _remaining_in_dense_25350, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_25357, 0), finch_size(G, 1))
                    end
                else
                    _frontier_in_dense_25359 = glam_release!(_frontier_in_dense_25359, glam_args)
                    _frontier_stored_25342 = glam_dimension_size(frontier, 0)
                    _push_pull_cost_25345 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _push_pull_cost_25346 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _push_pull_condition_25347 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _push_pull_condition_25347, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_70e9e7bc31344bbaa1228bdcd78b3510(_G_T_25340, _remaining_stored_25341, _frontier_stored_25342, __G_T_25340_stored_25343, G, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_25345, _push_pull_cost_25346, _push_pull_condition_25347)
                    _frontier_stored_25342 = glam_release!(_frontier_stored_25342, glam_args)
                    _push_pull_cost_25345 = glam_release!(_push_pull_cost_25345, glam_args)
                    _push_pull_cost_25346 = glam_release!(_push_pull_cost_25346, glam_args)
                    _remaining_stored_25341 = glam_release!(_remaining_stored_25341, glam_args)
                    if _push_pull_condition_25347[]
                        _push_pull_condition_25347 = glam_release!(_push_pull_condition_25347, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_25340, 0), ))
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_6c71da17a696432d8d06747adebb69e3(frontier, _G_T_25340, _remaining_alt_25348, __G_T_25340_stored_25343, _G_stored_25344, _frontier_alt_25357, _remaining_in_dense_25350, G, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_25340, 0))
                    else
                        _push_pull_condition_25347 = glam_release!(_push_pull_condition_25347, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_ffa33f9bb8094cafb0af97076908b39c(frontier, G, _remaining_alt_25348, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_in_dense_25350, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                    end
                end
                _degree_25329 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_remaining_alt_25348, 0), ))
                _semiring_operand_25338 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_remaining_alt_25348, 0), ))
                glam_release!(degree, glam_args)
                (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, _semiring_operand_25338, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e213043296c94062b54bf5447e90a1d3(_remaining_alt_25348, degree, delta, k, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_in_dense_25350, G, decomp, frontier, remaining, remaining_count, _degree_25329, _semiring_operand_25338, finch_size(_remaining_alt_25348, 0), finch_size(_degree_25329, 0))
                delta = glam_release!(delta, glam_args)
                __remaining_alt_25348_stored_25365 = glam_dimension_size(_remaining_alt_25348, 0)
                _frontier_est_25366 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _frontier_use_dense_25364 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_use_dense_25364, _remaining_alt_25348, _remaining_in_dense_25350, _semiring_operand_25338, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_559f4aed959e447891e34463fc198996(_semiring_operand_25338, __remaining_alt_25348_stored_25365, _frontier_alt_25357, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_est_25366, _frontier_use_dense_25364)
                __remaining_alt_25348_stored_25365 = glam_release!(__remaining_alt_25348_stored_25365, glam_args)
                _frontier_est_25366 = glam_release!(_frontier_est_25366, glam_args)
                if _frontier_use_dense_25364[]
                    _frontier_alt_25357 = glam_release!(_frontier_alt_25357, glam_args)
                    _frontier_alt_25357 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_25348, 0), ))
                    (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_use_dense_25364, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_45fceec8ed864f2e96363a98aec598cb(_remaining_alt_25348, _semiring_operand_25338, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_use_dense_25364, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_alt_25357, finch_size(_remaining_alt_25348, 0))
                    _semiring_operand_25338 = glam_release!(_semiring_operand_25338, glam_args)
                else
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_remaining_alt_25348, 0), ))
                    (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c3cb8ee294f94c6aaa0077766fdaa8c2(_remaining_alt_25348, _semiring_operand_25338, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_in_dense_25350, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_remaining_alt_25348, 0))
                    _frontier_use_dense_25364 = glam_release!(_frontier_use_dense_25364, glam_args)
                    _semiring_operand_25338 = glam_release!(_semiring_operand_25338, glam_args)
                    _frontier_stored_25367 = glam_dimension_size(frontier, 0)
                    _frontier_use_dense_25364 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_use_dense_25364, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_cd0ce821851543cbaea0e8713b65e32a(_frontier_stored_25367, frontier, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_25364)
                    _frontier_stored_25367 = glam_release!(_frontier_stored_25367, glam_args)
                    if _frontier_use_dense_25364[]
                        _frontier_alt_25357 = glam_release!(_frontier_alt_25357, glam_args)
                        _frontier_alt_25357 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_use_dense_25364, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_d470ec3e07184089a54b4dbc9bb81e4b(frontier, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_use_dense_25364, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_25357, finch_size(frontier, 0))
                    end
                end
                _frontier_in_dense_25359 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_5e8cca76eff94f30beaec292b7ff54fe(_frontier_use_dense_25364, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_25359)
                _frontier_use_dense_25364 = glam_release!(_frontier_use_dense_25364, glam_args)
            end
            if _frontier_in_dense_25359[]
                frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_19c1fa7420894079815a64fcdb3af532(_frontier_alt_25357, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, frontier_count, finch_size(_frontier_alt_25357, 0))
            else
                frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_79d0e7af83044fa9a400cdcdb953708f(frontier, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, k, remaining, remaining_count, frontier_count, finch_size(frontier, 0))
            end
            _condition_25337 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _condition_25337, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_acf6092a3d9f482f89beef62ce0416c1(frontier_count, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_alt_25357, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_in_dense_25350, G, decomp, degree, frontier, k, remaining, remaining_count, _condition_25337)
        end
        _condition_25337 = glam_release!(_condition_25337, glam_args)
        _remaining_in_alt_25356 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_in_dense_25359, _remaining_alt_25348, _remaining_in_alt_25356, G, decomp, degree, k, remaining, remaining_count, ) = kernel_8f5d2bd7f85447cca0a3ce0368c67d87(_remaining_in_dense_25350, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_in_dense_25359, _remaining_alt_25348, G, decomp, degree, k, remaining, remaining_count, _remaining_in_alt_25356)
        _frontier_alt_25357 = glam_release!(_frontier_alt_25357, glam_args)
        _remaining_in_dense_25350 = glam_release!(_remaining_in_dense_25350, glam_args)
        frontier = glam_release!(frontier, glam_args)
        frontier_count = glam_release!(frontier_count, glam_args)
        if _remaining_in_alt_25356[]
            _remaining_in_alt_25356 = glam_release!(_remaining_in_alt_25356, glam_args)
            remaining = glam_release!(remaining, glam_args)
            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_25348, 0), ))
            (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_in_dense_25359, G, decomp, degree, k, remaining, remaining_count, ) = kernel_66158f8785e94970a1722d87de636478(_remaining_alt_25348, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _frontier_in_dense_25359, G, decomp, degree, k, remaining_count, remaining, finch_size(_remaining_alt_25348, 0))
            _remaining_alt_25348 = glam_release!(_remaining_alt_25348, glam_args)
        else
            _remaining_in_alt_25356 = glam_release!(_remaining_in_alt_25356, glam_args)
            _remaining_alt_25348 = glam_release!(_remaining_alt_25348, glam_args)
        end
        if _frontier_in_dense_25359[]
            _frontier_in_dense_25359 = glam_release!(_frontier_in_dense_25359, glam_args)
        else
            _frontier_in_dense_25359 = glam_release!(_frontier_in_dense_25359, glam_args)
        end
        _condition_25336 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, _condition_25336, G, decomp, degree, k, remaining, remaining_count, ) = kernel_14c4d9c983e246b3bf47760e624f181e(remaining_count, __G_T_25340_stored_25343, _G_T_25340, _G_stored_25344, G, decomp, degree, k, remaining, _condition_25336)
    end
    _condition_25336 = glam_release!(_condition_25336, glam_args)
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
