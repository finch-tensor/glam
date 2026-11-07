module Glam_bfs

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_f05c3d4170aa484dbc1afaff63504629(v0,v1,v2)
        v2[] := finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#2 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2, G, frontier
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_d5efd29dfb2c4035812a0a5d6bd5cd64(v0,v1,v2,v3)
        v0[identity(v1[] + 1)] := true
        v3[] := finch_size(v2,0)
        return v3,v2,v0
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #init_arg#3 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#3, G, frontier, level
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_d973a7ccd5174fee8f85d6665b99dbc7(v0,v1,v2,v3)
        v3[] := finch_size(v0,0)
        return v3,v0,v1,v2
    end
end)

# block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#4 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#4, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_770ce05fae9d4182a83c5241a7b091f9(v0,v1,v2,v3,v4,v5,v6)
        v4[] := 1
        v5[] := true
        v6[] := finch_size(v0,0)
        return v6,v1,v0,v2,v4,v5,v3
    end
end)

# block kernel 4
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #init_arg#9 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#0, #init_arg#9, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_45f99db7f77042bf9717e67bd3916578(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := finch_size(v0,0)
        return v1,v7,v2,v0,v3,v4,v5,v6
    end
end)

# block kernel 5
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#10 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#0, #frontier_alt#8, #frontier_in_dense#10, #init_arg#16, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_4087f70400bf44438a7b416742697c8d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := false
        v9[] := finch_size(v0,0)
        return v1,v2,v8,v9,v3,v4,v5,v6,v7,v0
    end
end)

# block kernel 6
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#10 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#28 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#0, #frontier_alt#8, #frontier_in_dense#10, #init_arg#28, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_a1c6e0e8ffb24ef8a6865d40f2a69104(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := false
        v11[] := finch_size(v0,0)
        return v0,v1,v2,v11,v3,v10,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 7
# arguments: ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#10 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_in_dense#29, #frontier#0, #frontier_alt#8, #frontier_in_dense#10, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aa20c63146a94581851c4991f8793c4e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 8
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_e9e5eba35df240599b75d7c61b9d427b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11)
        for v19 = 1:v11
            v0[v19] |= (v1[v19] * v2[])
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v2,v9
    end
end)

# block kernel 9
# arguments: #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_use_dense#18, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
    Finch.@finch_kernel function kernel_861fded81de04388b6257c3086e67312(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11)
        for v19 = 1:v11
            v0[v19] |= v1[v19]
        end
        v9[] := true
        return v2,v3,v1,v0,v9,v4,v5,v6,v7,v8
    end
end)

# block kernel 10
# arguments: #visited_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_est#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_use_dense#18, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_928576e657934e5bb5edbfe215c09ac4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := min((v0[] + max(finch_size(v1,0),1)),finch_size(v2,0))
        v11[] := (v10[] > (0.1 * finch_size(v2,0)))
        return v3,v4,v1,v2,v11,v5,v6,v7,v8,v9
    end
end)

# block kernel 11
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_use_dense#18, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = 1
    Finch.@finch_kernel function kernel_5c80f3b82195463086fd2f4ac117dcbe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= false
        for v19 = 1:v10
            v9[v19] <<Finch.initwrite(false)>>= Finch.or(v0[v19],v1[v19])
        end
        return v2,v3,v1,v9,v4,v5,v6,v7,v8,v0
    end
end)

# block kernel 12
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = 1
    Finch.@finch_kernel function kernel_0f6788196ae345509fd2364703dcc362(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
        for v18 = 1:v10
            if !isequal(v1[v18],false)
                v0[v18] |= v1[v18]
            end
        end
        return v2,v3,v1,v4,v5,v6,v7,v8,v0
    end
end)

# block kernel 13
# arguments: #visited_stored#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_use_dense#18, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_573f1449e2574918bc11938139553ffe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v10,v6,v7,v8,v9,v1
    end
end)

# block kernel 14
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_use_dense#18, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = 1
    Finch.@finch_kernel function kernel_f8c080358aa24c15bb8e0623fd47fe48(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= false
        for v19 = 1:v10
            v9[v19] <<Finch.initwrite(false)>>= v0[v19]
        end
        return v1,v2,v3,v9,v4,v5,v6,v7,v8,v0
    end
end)

# block kernel 15
# arguments: #visited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, #visited_use_dense#18, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e6cc39a6335a4e44b8106ac466bc07be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v10,v0,v5,v6,v7,v8,v9
    end
end)

# block kernel 16
# arguments: #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#31 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_est#32 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_use_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_use_dense#30, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8612cc43ebfe4aa58dc4c83642f060bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := min((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1)),finch_size(v4,0))
        v12[] := (v11[] > (0.1 * finch_size(v4,0)))
        return v4,v12,v5,v0,v2,v6,v1,v7,v8,v9,v10
    end
end)

# block kernel 17
# arguments: #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, ##frontier#0_use_dense#30, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_a194abc8b86f4fd5b20be3eb4962b963(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= false
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                for v21 = 1:v13
                    v10[v21] |= Finch.and(Finch.and(v0[v20],v1[v21,v20]),!(v2[v21]))
                end
            end
        end
        return v10,v3,v4,v0,v2,v5,v1,v6,v7,v8,v9
    end
end)

# block kernel 18
# arguments: #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_36c6fdf69d9041b68c3ad6e561cd022f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v9 .= false
        for v19 = 1:v10
            if !isequal(v0[v19],false)
                for v20 = 1:v12
                    if !isequal(Finch.and(Finch.and(v0[v19],v1[v20,v19]),!(v2[v20])),false)
                        v9[v20] |= Finch.and(Finch.and(v0[v19],v1[v20,v19]),!(v2[v20]))
                    end
                end
            end
        end
        return v3,v9,v0,v2,v4,v1,v5,v6,v7,v8
    end
end)

# block kernel 19
# arguments: ##frontier#0_stored#33 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_use_dense#30, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fcdc4debb0414e7a9680830678b65f98(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v11,v1,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 20
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, ##frontier#0_use_dense#30, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = 1
    Finch.@finch_kernel function kernel_296b1d332082439da223811b4d3b2137(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v20 = 1:v11
            v10[v20] <<Finch.initwrite(false)>>= v0[v20]
        end
        return v10,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 21
# arguments: ##frontier#0_use_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_in_dense#29, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c002c2653385484683e3bd4473473db5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 22
# arguments: #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_stored#48 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#35 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_est#36 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_use_dense#34 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_use_dense#34, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5d361cb02f574a6b9794c6c9cdbad933(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min((finch_size(v2,0) - v3[]),v4[]),1)),finch_size(v5,0))
        v13[] := (v12[] > (0.1 * finch_size(v5,0)))
        return v5,v13,v6,v0,v7,v8,v1,v9,v10,v11,v2
    end
end)

# block kernel 23
# arguments: #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#34 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, ##frontier#0_use_dense#34, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_6d56804311cc4f2f8b8716e1c97f3ff9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= false
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                for v21 = 1:v13
                    v10[v21] |= Finch.and(Finch.and(v0[v20],v1[v21,v20]),!(v2[Finch.follow(v21)]))
                end
            end
        end
        return v10,v3,v4,v0,v5,v6,v1,v7,v8,v9,v2
    end
end)

# block kernel 24
# arguments: #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_c432fd3362e243328209f0c121080930(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v9 .= false
        for v19 = 1:v10
            if !isequal(v0[v19],false)
                for v20 = 1:v12
                    if !isequal(Finch.and(Finch.and(v0[v19],v1[v20,v19]),!(v2[Finch.follow(v20)])),false)
                        v9[v20] |= Finch.and(Finch.and(v0[v19],v1[v20,v19]),!(v2[Finch.follow(v20)]))
                    end
                end
            end
        end
        return v3,v9,v0,v4,v5,v1,v6,v7,v8,v2
    end
end)

# block kernel 25
# arguments: ##frontier#0_stored#37 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#34 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_use_dense#34, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
# reuses kernel_fcdc4debb0414e7a9680830678b65f98

# block kernel 26
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#34 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, ##frontier#0_use_dense#34, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
# reuses kernel_296b1d332082439da223811b4d3b2137

# block kernel 27
# arguments: ##frontier#0_use_dense#34 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_in_dense#29, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
# reuses kernel_c002c2653385484683e3bd4473473db5

# block kernel 28
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_6e24b60d94a04af68c13f62e68a73a32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11)
        for v19 = 1:v11
            v0[v19] |= (v1[v19] * v2[])
        end
        return v3,v4,v5,v6,v7,v8,v1,v0,v2,v9
    end
end)

# block kernel 29
# arguments: #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_use_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_use_dense#22, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
    Finch.@finch_kernel function kernel_40f5969a1cd8445eae6e23d2cedbae60(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11)
        for v19 = 1:v11
            v0[v19] |= v1[v19]
        end
        v9[] := true
        return v2,v3,v4,v0,v9,v5,v1,v6,v7,v8
    end
end)

# block kernel 30
# arguments: #visited_stored#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#23 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_est#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_use_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_use_dense#22, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_11b3696d3f224062a74abdcd1efdf8ef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := min((v0[] + max(v1[],1)),finch_size(v2,0))
        v12[] := (v11[] > (0.1 * finch_size(v2,0)))
        return v3,v4,v5,v2,v12,v6,v7,v8,v9,v10
    end
end)

# block kernel 31
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_use_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_use_dense#22, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = 1
    Finch.@finch_kernel function kernel_f8e22caa62dd479f80b86665b54949a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= false
        for v19 = 1:v10
            v9[v19] <<Finch.initwrite(false)>>= Finch.or(v0[v19],v1[v19])
        end
        return v2,v3,v4,v9,v5,v6,v1,v7,v8,v0
    end
end)

# block kernel 32
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = 1
    Finch.@finch_kernel function kernel_52d9e155e641480a82fb36a1427aaec2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
        for v18 = 1:v10
            if !isequal(v1[v18],false)
                v0[v18] |= v1[v18]
            end
        end
        return v2,v3,v4,v5,v6,v1,v7,v8,v0
    end
end)

# block kernel 33
# arguments: #visited_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_use_dense#22, G, frontier, level, level_idx, visited
# reuses kernel_573f1449e2574918bc11938139553ffe

# block kernel 34
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_use_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_use_dense#22, G, frontier, level, level_idx, visited
# reuses kernel_f8c080358aa24c15bb8e0623fd47fe48

# block kernel 35
# arguments: #visited_use_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, #visited_use_dense#22, G, frontier, level, level_idx, visited
# reuses kernel_e6cc39a6335a4e44b8106ac466bc07be

# block kernel 36
# arguments: #frontier_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#40 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_est#41 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_use_dense#38 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_use_dense#38, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_78e6b831dbdc40e2ace87b7a1f3b2f52(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1)),finch_size(v4,0))
        v13[] := (v12[] > (0.1 * finch_size(v4,0)))
        return v4,v13,v5,v6,v2,v7,v1,v8,v9,v10,v11
    end
end)

# block kernel 37
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#38 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, ##frontier#0_use_dense#38, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_693d365e31034886b0116228246fb930(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= false
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                for v21 = 1:v13
                    v10[v21] |= Finch.and(Finch.and(v0[v20],v1[v21,v20]),!(v2[v21]))
                end
            end
        end
        return v10,v3,v4,v5,v2,v6,v1,v0,v7,v8,v9
    end
end)

# block kernel 38
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_66182213d6e44f34b2d7615745777395(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v9 .= false
        for v19 = 1:v10
            if !isequal(v0[v19],false)
                for v20 = 1:v12
                    if !isequal(Finch.and(Finch.and(v0[v19],v1[v20,v19]),!(v2[v20])),false)
                        v9[v20] |= Finch.and(Finch.and(v0[v19],v1[v20,v19]),!(v2[v20]))
                    end
                end
            end
        end
        return v3,v9,v4,v2,v5,v1,v0,v6,v7,v8
    end
end)

# block kernel 39
# arguments: ##frontier#0_stored#42 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#38 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_use_dense#38, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
# reuses kernel_fcdc4debb0414e7a9680830678b65f98

# block kernel 40
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#38 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, ##frontier#0_use_dense#38, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
# reuses kernel_296b1d332082439da223811b4d3b2137

# block kernel 41
# arguments: ##frontier#0_use_dense#38 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_in_dense#29, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
# reuses kernel_c002c2653385484683e3bd4473473db5

# block kernel 42
# arguments: #frontier_stored#44 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_stored#49 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_est#46 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_use_dense#43 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_use_dense#43, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_eda5355794954faebef61ab4be0358df(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min((max(min(v0[],finch_size(v1,0)),1) * max(min((finch_size(v2,0) - v3[]),v4[]),1)),finch_size(v5,0))
        v14[] := (v13[] > (0.1 * finch_size(v5,0)))
        return v5,v14,v6,v7,v8,v9,v1,v10,v11,v12,v2
    end
end)

# block kernel 43
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#43 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, ##frontier#0_use_dense#43, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_51390816ae714da0a9d4eed8eaf26454(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= false
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                for v21 = 1:v13
                    v10[v21] |= Finch.and(Finch.and(v0[v20],v1[v21,v20]),!(v2[Finch.follow(v21)]))
                end
            end
        end
        return v10,v3,v4,v5,v6,v7,v1,v0,v8,v9,v2
    end
end)

# block kernel 44
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_7ee18a9346f44efc9ec1d44cb26a42f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v9 .= false
        for v19 = 1:v10
            if !isequal(v0[v19],false)
                for v20 = 1:v12
                    if !isequal(Finch.and(Finch.and(v0[v19],v1[v20,v19]),!(v2[Finch.follow(v20)])),false)
                        v9[v20] |= Finch.and(Finch.and(v0[v19],v1[v20,v19]),!(v2[Finch.follow(v20)]))
                    end
                end
            end
        end
        return v3,v9,v4,v5,v6,v1,v0,v7,v8,v2
    end
end)

# block kernel 45
# arguments: ##frontier#0_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#43 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_use_dense#43, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
# reuses kernel_fcdc4debb0414e7a9680830678b65f98

# block kernel 46
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#43 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, ##frontier#0_use_dense#43, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
# reuses kernel_296b1d332082439da223811b4d3b2137

# block kernel 47
# arguments: ##frontier#0_use_dense#43 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_in_dense#29, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
# reuses kernel_c002c2653385484683e3bd4473473db5

# block kernel 48
# arguments: ##frontier#0_stored#12 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#29 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_est#13 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#11 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_in_dense#29, #frontier#0, #frontier_alt#8, #frontier_use_dense#11, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_166e84df5fe34850a2ea47a5c4fa130d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min(max(v0[],1),finch_size(v1,0))
        v13[] := (v12[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v1,v13,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 49
# arguments: ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#29 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#11 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, ##frontier#0_in_dense#29, #frontier#0, #frontier_alt#8, #frontier_use_dense#11, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_473e73bcca904bafaa3d2b37d1cea71a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            v11[v21] <<Finch.initwrite(false)>>= v0[v21]
        end
        return v0,v1,v2,v11,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 50
# arguments: ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#29 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, ##frontier#0_in_dense#29, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_b3362dd44768415089fd62b8cad768b9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                v10[v20] <<Finch.initwrite(false)>>= v0[v20]
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v10,v7,v8,v9
    end
end)

# block kernel 51
# arguments: #frontier_stored#14 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#29 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#11 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_in_dense#29, #frontier#0, #frontier_alt#8, #frontier_use_dense#11, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3b6a7331ea254a26bc0c93e42913e13f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v12,v6,v7,v8,v1,v9,v10,v11
    end
end)

# block kernel 52
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#29 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#11 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, ##frontier#0_in_dense#29, #frontier#0, #frontier_alt#8, #frontier_use_dense#11, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_30a240ca7a354c55be68d24c2390e083(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            v11[v21] <<Finch.initwrite(false)>>= v0[v21]
        end
        return v1,v2,v3,v11,v4,v5,v6,v7,v0,v8,v9,v10
    end
end)

# block kernel 53
# arguments: ##frontier#0_stored#12 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#29 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_est#13 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#11 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_in_dense#29, #frontier#0, #frontier_alt#8, #frontier_use_dense#11, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
# reuses kernel_166e84df5fe34850a2ea47a5c4fa130d

# block kernel 54
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#29 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_use_dense#11 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, ##frontier#0_in_dense#29, #frontier#0, #frontier_alt#8, #frontier_use_dense#11, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_74404e3b7ffc4f4cbd43d4a7e7abd861(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            v11[v21] <<Finch.initwrite(false)>>= v0[v21]
        end
        return v1,v2,v0,v11,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 55
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#29 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, ##frontier#0_in_dense#29, #frontier#0, #frontier_alt#8, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_ccbaa941119544d79996c4df93916888(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                v10[v20] <<Finch.initwrite(false)>>= v0[v20]
            end
        end
        return v1,v2,v0,v3,v4,v5,v6,v10,v7,v8,v9
    end
end)

# block kernel 56
# arguments: #frontier_stored#14 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#29 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#11 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_in_dense#29, #frontier#0, #frontier_alt#8, #frontier_use_dense#11, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
# reuses kernel_3b6a7331ea254a26bc0c93e42913e13f

# block kernel 57
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#29 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_use_dense#11 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#27, ##frontier#0_in_dense#29, #frontier#0, #frontier_alt#8, #frontier_use_dense#11, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
# reuses kernel_74404e3b7ffc4f4cbd43d4a7e7abd861

# block kernel 58
# arguments: #frontier_use_dense#11 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#29 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#10 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_in_dense#29, #frontier#0, #frontier_alt#8, #frontier_in_dense#10, #frontier_use_dense#11, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_91f7eccf2d7c420d91bf0e846e7cb959(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v12,v0,v6,v7,v8,v9,v10,v1,v11
    end
end)

# block kernel 59
# arguments: #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#29 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#10 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_in_dense#29, #frontier#0, #frontier_alt#8, #frontier_in_dense#10, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
    Finch.@finch_kernel function kernel_aaeb2afedeaa4dce9252472b3f493132(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v22 = 1:v13
            v12[] |= v0[v22]
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10,v12,v11
    end
end)

# block kernel 60
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#29 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#10 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#17 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#27, ##frontier#0_in_dense#29, #frontier#0, #frontier_alt#8, #frontier_in_dense#10, #visited_alt#15, #visited_in_dense#17, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
    Finch.@finch_kernel function kernel_6fc8a05861824efa8c9eb8de688f35b2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v22 = 1:v13
            v12[] |= v0[v22]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v12,v11
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))
glam_alloc_5(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))

function bfs(G, source)
    local _init_arg_1, frontier, _init_arg_2, level, _init_arg_3, visited, level_idx, nonempty, _init_arg_4, _frontier_0, _init_arg_9, _frontier_alt_8, _frontier_in_dense_10, _init_arg_16, _visited_alt_15, _visited_in_dense_17, _init_arg_28, __frontier_0_alt_27, __frontier_0_in_dense_29, _visited_use_dense_18, _visited_stored_19, _visited_est_20, _visited_stored_21, _G_stored_31, __frontier_0_est_32, __frontier_0_use_dense_30, __frontier_0_stored_33, _visited_stored_48, _G_stored_35, __frontier_0_est_36, __frontier_0_use_dense_34, __frontier_0_stored_37, _visited_use_dense_22, _frontier_stored_23, _visited_stored_24, _visited_est_25, _visited_stored_26, _frontier_stored_39, _G_stored_40, __frontier_0_est_41, __frontier_0_use_dense_38, __frontier_0_stored_42, _visited_stored_49, _frontier_stored_44, _G_stored_45, __frontier_0_est_46, __frontier_0_use_dense_43, __frontier_0_stored_47, __frontier_0_stored_12, _frontier_est_13, _frontier_use_dense_11, _frontier_stored_14
    glam_args = (G, source, )
    _init_arg_1 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1, G, source, ) = kernel_f05c3d4170aa484dbc1afaff63504629(G, source, _init_arg_1)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1[]))), Int(_init_arg_1[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1[])), Finch.PlusOneVector(Int64[])))
    _init_arg_1 = glam_release!(_init_arg_1, glam_args)
    _init_arg_2 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2, G, frontier, ) = kernel_d5efd29dfb2c4035812a0a5d6bd5cd64(frontier, source, G, _init_arg_2)
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_2[]))), Int(_init_arg_2[])))
    _init_arg_2 = glam_release!(_init_arg_2, glam_args)
    _init_arg_3 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_3, G, frontier, level, ) = kernel_d973a7ccd5174fee8f85d6665b99dbc7(G, frontier, level, _init_arg_3)
    visited = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_3[]))), Int(_init_arg_3[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_3[])), Finch.PlusOneVector(Int64[])))
    _init_arg_3 = glam_release!(_init_arg_3, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_4 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_4, G, frontier, level, level_idx, nonempty, visited, ) = kernel_770ce05fae9d4182a83c5241a7b091f9(frontier, G, level, visited, level_idx, nonempty, _init_arg_4)
    _frontier_0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_4[]))), Int(_init_arg_4[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_4[])), Finch.PlusOneVector(Int64[])))
    _init_arg_4 = glam_release!(_init_arg_4, glam_args)
    _init_arg_9 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_0, _init_arg_9, G, frontier, level, level_idx, nonempty, visited, ) = kernel_45f99db7f77042bf9717e67bd3916578(frontier, _frontier_0, G, level, level_idx, nonempty, visited, _init_arg_9)
    _frontier_alt_8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_9[]))), Int(_init_arg_9[])))
    _init_arg_9 = glam_release!(_init_arg_9, glam_args)
    _frontier_in_dense_10 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_16 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_0, _frontier_alt_8, _frontier_in_dense_10, _init_arg_16, G, frontier, level, level_idx, nonempty, visited, ) = kernel_4087f70400bf44438a7b416742697c8d(visited, _frontier_0, _frontier_alt_8, G, frontier, level, level_idx, nonempty, _frontier_in_dense_10, _init_arg_16)
    _visited_alt_15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_16[]))), Int(_init_arg_16[])))
    _init_arg_16 = glam_release!(_init_arg_16, glam_args)
    _visited_in_dense_17 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_28 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_0, _frontier_alt_8, _frontier_in_dense_10, _init_arg_28, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, nonempty, visited, ) = kernel_a1c6e0e8ffb24ef8a6865d40f2a69104(_frontier_0, _frontier_alt_8, _frontier_in_dense_10, _visited_alt_15, G, frontier, level, level_idx, nonempty, visited, _visited_in_dense_17, _init_arg_28)
    __frontier_0_alt_27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_28[]))), Int(_init_arg_28[])))
    _init_arg_28 = glam_release!(_init_arg_28, glam_args)
    __frontier_0_in_dense_29 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _frontier_in_dense_10, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, nonempty, visited, ) = kernel_aa20c63146a94581851c4991f8793c4e(__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _frontier_in_dense_10, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, nonempty, visited, __frontier_0_in_dense_29)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_0_in_dense_29 = glam_release!(__frontier_0_in_dense_29, glam_args)
        if _frontier_in_dense_10[]
            _frontier_in_dense_10 = glam_release!(_frontier_in_dense_10, glam_args)
            (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_e9e5eba35df240599b75d7c61b9d427b(level, _frontier_alt_8, level_idx, __frontier_0_alt_27, _frontier_0, _visited_alt_15, _visited_in_dense_17, G, frontier, visited, finch_size(_frontier_alt_8, 0))
            if _visited_in_dense_17[]
                _visited_in_dense_17 = glam_release!(_visited_in_dense_17, glam_args)
                _visited_use_dense_18 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_use_dense_18, G, frontier, level, level_idx, visited, ) = kernel_861fded81de04388b6257c3086e67312(_visited_alt_15, _frontier_alt_8, __frontier_0_alt_27, _frontier_0, G, frontier, level, level_idx, visited, _visited_use_dense_18, finch_size(_frontier_alt_8, 0))
            else
                _visited_in_dense_17 = glam_release!(_visited_in_dense_17, glam_args)
                _visited_stored_19 = glam_dimension_size(visited, 0)
                _visited_est_20 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _visited_use_dense_18 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_use_dense_18, G, frontier, level, level_idx, visited, ) = kernel_928576e657934e5bb5edbfe215c09ac4(_visited_stored_19, _frontier_alt_8, _visited_alt_15, __frontier_0_alt_27, _frontier_0, G, frontier, level, level_idx, visited, _visited_est_20, _visited_use_dense_18)
                _visited_est_20 = glam_release!(_visited_est_20, glam_args)
                _visited_stored_19 = glam_release!(_visited_stored_19, glam_args)
                if _visited_use_dense_18[]
                    _visited_alt_15 = glam_release!(_visited_alt_15, glam_args)
                    _visited_alt_15 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), ))
                    (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_use_dense_18, G, frontier, level, level_idx, visited, ) = kernel_5c80f3b82195463086fd2f4ac117dcbe(visited, _frontier_alt_8, __frontier_0_alt_27, _frontier_0, _visited_use_dense_18, G, frontier, level, level_idx, _visited_alt_15, finch_size(visited, 0))
                else
                    (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, G, frontier, level, level_idx, visited, ) = kernel_0f6788196ae345509fd2364703dcc362(visited, _frontier_alt_8, __frontier_0_alt_27, _frontier_0, _visited_alt_15, G, frontier, level, level_idx, finch_size(_frontier_alt_8, 0))
                    _visited_use_dense_18 = glam_release!(_visited_use_dense_18, glam_args)
                    _visited_stored_21 = glam_dimension_size(visited, 0)
                    _visited_use_dense_18 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_use_dense_18, G, frontier, level, level_idx, visited, ) = kernel_573f1449e2574918bc11938139553ffe(_visited_stored_21, visited, __frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, G, frontier, level, level_idx, _visited_use_dense_18)
                    _visited_stored_21 = glam_release!(_visited_stored_21, glam_args)
                    if _visited_use_dense_18[]
                        _visited_alt_15 = glam_release!(_visited_alt_15, glam_args)
                        _visited_alt_15 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), ))
                        (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_use_dense_18, G, frontier, level, level_idx, visited, ) = kernel_f8c080358aa24c15bb8e0623fd47fe48(visited, __frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_use_dense_18, G, frontier, level, level_idx, _visited_alt_15, finch_size(visited, 0))
                    end
                end
            end
            _visited_in_dense_17 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, _visited_use_dense_18, G, frontier, level, level_idx, visited, ) = kernel_e6cc39a6335a4e44b8106ac466bc07be(_visited_use_dense_18, __frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, G, frontier, level, level_idx, visited, _visited_in_dense_17)
            if _visited_use_dense_18[]
                _visited_use_dense_18 = glam_release!(_visited_use_dense_18, glam_args)
                _G_stored_31 = glam_dimension_size(G, 1)
                __frontier_0_est_32 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_0_use_dense_30 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_27, __frontier_0_use_dense_30, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_8612cc43ebfe4aa58dc4c83642f060bb(_frontier_alt_8, G, _visited_alt_15, _G_stored_31, __frontier_0_alt_27, _frontier_0, _visited_in_dense_17, frontier, level, level_idx, visited, __frontier_0_est_32, __frontier_0_use_dense_30)
                __frontier_0_est_32 = glam_release!(__frontier_0_est_32, glam_args)
                _G_stored_31 = glam_release!(_G_stored_31, glam_args)
                if __frontier_0_use_dense_30[]
                    __frontier_0_alt_27 = glam_release!(__frontier_0_alt_27, glam_args)
                    __frontier_0_alt_27 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                    (__frontier_0_alt_27, __frontier_0_use_dense_30, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_a194abc8b86f4fd5b20be3eb4962b963(_frontier_alt_8, G, _visited_alt_15, __frontier_0_use_dense_30, _frontier_0, _visited_in_dense_17, frontier, level, level_idx, visited, __frontier_0_alt_27, finch_size(_frontier_alt_8, 0), finch_size(G, 1))
                else
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_36c6fdf69d9041b68c3ad6e561cd022f(_frontier_alt_8, G, _visited_alt_15, __frontier_0_alt_27, _visited_in_dense_17, frontier, level, level_idx, visited, _frontier_0, finch_size(_frontier_alt_8, 0), finch_size(G, 1))
                    __frontier_0_use_dense_30 = glam_release!(__frontier_0_use_dense_30, glam_args)
                    __frontier_0_stored_33 = glam_dimension_size(_frontier_0, 0)
                    __frontier_0_use_dense_30 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_27, __frontier_0_use_dense_30, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_fcdc4debb0414e7a9680830678b65f98(__frontier_0_stored_33, _frontier_0, __frontier_0_alt_27, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, __frontier_0_use_dense_30)
                    __frontier_0_stored_33 = glam_release!(__frontier_0_stored_33, glam_args)
                    if __frontier_0_use_dense_30[]
                        __frontier_0_alt_27 = glam_release!(__frontier_0_alt_27, glam_args)
                        __frontier_0_alt_27 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                        (__frontier_0_alt_27, __frontier_0_use_dense_30, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_296b1d332082439da223811b4d3b2137(_frontier_0, __frontier_0_use_dense_30, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, __frontier_0_alt_27, finch_size(_frontier_0, 0))
                    end
                end
                __frontier_0_in_dense_29 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_c002c2653385484683e3bd4473473db5(__frontier_0_use_dense_30, __frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, __frontier_0_in_dense_29)
                __frontier_0_use_dense_30 = glam_release!(__frontier_0_use_dense_30, glam_args)
            else
                _visited_use_dense_18 = glam_release!(_visited_use_dense_18, glam_args)
                _visited_stored_48 = glam_dimension_size(visited, 0)
                _G_stored_35 = glam_dimension_size(G, 1)
                __frontier_0_est_36 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_0_use_dense_34 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_27, __frontier_0_use_dense_34, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_5d361cb02f574a6b9794c6c9cdbad933(_frontier_alt_8, G, visited, _visited_stored_48, _G_stored_35, __frontier_0_alt_27, _frontier_0, _visited_alt_15, _visited_in_dense_17, frontier, level, level_idx, __frontier_0_est_36, __frontier_0_use_dense_34)
                __frontier_0_est_36 = glam_release!(__frontier_0_est_36, glam_args)
                _G_stored_35 = glam_release!(_G_stored_35, glam_args)
                _visited_stored_48 = glam_release!(_visited_stored_48, glam_args)
                if __frontier_0_use_dense_34[]
                    __frontier_0_alt_27 = glam_release!(__frontier_0_alt_27, glam_args)
                    __frontier_0_alt_27 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                    (__frontier_0_alt_27, __frontier_0_use_dense_34, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_6d56804311cc4f2f8b8716e1c97f3ff9(_frontier_alt_8, G, visited, __frontier_0_use_dense_34, _frontier_0, _visited_alt_15, _visited_in_dense_17, frontier, level, level_idx, __frontier_0_alt_27, finch_size(_frontier_alt_8, 0), finch_size(G, 1))
                else
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_c432fd3362e243328209f0c121080930(_frontier_alt_8, G, visited, __frontier_0_alt_27, _visited_alt_15, _visited_in_dense_17, frontier, level, level_idx, _frontier_0, finch_size(_frontier_alt_8, 0), finch_size(G, 1))
                    __frontier_0_use_dense_34 = glam_release!(__frontier_0_use_dense_34, glam_args)
                    __frontier_0_stored_37 = glam_dimension_size(_frontier_0, 0)
                    __frontier_0_use_dense_34 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_27, __frontier_0_use_dense_34, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_fcdc4debb0414e7a9680830678b65f98(__frontier_0_stored_37, _frontier_0, __frontier_0_alt_27, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, __frontier_0_use_dense_34)
                    __frontier_0_stored_37 = glam_release!(__frontier_0_stored_37, glam_args)
                    if __frontier_0_use_dense_34[]
                        __frontier_0_alt_27 = glam_release!(__frontier_0_alt_27, glam_args)
                        __frontier_0_alt_27 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                        (__frontier_0_alt_27, __frontier_0_use_dense_34, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_296b1d332082439da223811b4d3b2137(_frontier_0, __frontier_0_use_dense_34, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, __frontier_0_alt_27, finch_size(_frontier_0, 0))
                    end
                end
                __frontier_0_in_dense_29 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_c002c2653385484683e3bd4473473db5(__frontier_0_use_dense_34, __frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, __frontier_0_in_dense_29)
                __frontier_0_use_dense_34 = glam_release!(__frontier_0_use_dense_34, glam_args)
            end
        else
            _frontier_in_dense_10 = glam_release!(_frontier_in_dense_10, glam_args)
            (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_6e24b60d94a04af68c13f62e68a73a32(level, frontier, level_idx, __frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, visited, finch_size(frontier, 0))
            if _visited_in_dense_17[]
                _visited_in_dense_17 = glam_release!(_visited_in_dense_17, glam_args)
                _visited_use_dense_22 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_use_dense_22, G, frontier, level, level_idx, visited, ) = kernel_40f5969a1cd8445eae6e23d2cedbae60(_visited_alt_15, frontier, __frontier_0_alt_27, _frontier_0, _frontier_alt_8, G, level, level_idx, visited, _visited_use_dense_22, finch_size(frontier, 0))
            else
                _visited_in_dense_17 = glam_release!(_visited_in_dense_17, glam_args)
                _frontier_stored_23 = glam_dimension_size(frontier, 0)
                _visited_stored_24 = glam_dimension_size(visited, 0)
                _visited_est_25 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _visited_use_dense_22 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_use_dense_22, G, frontier, level, level_idx, visited, ) = kernel_11b3696d3f224062a74abdcd1efdf8ef(_visited_stored_24, _frontier_stored_23, _visited_alt_15, __frontier_0_alt_27, _frontier_0, _frontier_alt_8, G, frontier, level, level_idx, visited, _visited_est_25, _visited_use_dense_22)
                _frontier_stored_23 = glam_release!(_frontier_stored_23, glam_args)
                _visited_est_25 = glam_release!(_visited_est_25, glam_args)
                _visited_stored_24 = glam_release!(_visited_stored_24, glam_args)
                if _visited_use_dense_22[]
                    _visited_alt_15 = glam_release!(_visited_alt_15, glam_args)
                    _visited_alt_15 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), ))
                    (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_use_dense_22, G, frontier, level, level_idx, visited, ) = kernel_f8e22caa62dd479f80b86665b54949a2(visited, frontier, __frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_use_dense_22, G, level, level_idx, _visited_alt_15, finch_size(visited, 0))
                else
                    (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, G, frontier, level, level_idx, visited, ) = kernel_52d9e155e641480a82fb36a1427aaec2(visited, frontier, __frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, G, level, level_idx, finch_size(frontier, 0))
                    _visited_use_dense_22 = glam_release!(_visited_use_dense_22, glam_args)
                    _visited_stored_26 = glam_dimension_size(visited, 0)
                    _visited_use_dense_22 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_use_dense_22, G, frontier, level, level_idx, visited, ) = kernel_573f1449e2574918bc11938139553ffe(_visited_stored_26, visited, __frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, G, frontier, level, level_idx, _visited_use_dense_22)
                    _visited_stored_26 = glam_release!(_visited_stored_26, glam_args)
                    if _visited_use_dense_22[]
                        _visited_alt_15 = glam_release!(_visited_alt_15, glam_args)
                        _visited_alt_15 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), ))
                        (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_use_dense_22, G, frontier, level, level_idx, visited, ) = kernel_f8c080358aa24c15bb8e0623fd47fe48(visited, __frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_use_dense_22, G, frontier, level, level_idx, _visited_alt_15, finch_size(visited, 0))
                    end
                end
            end
            _visited_in_dense_17 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, _visited_use_dense_22, G, frontier, level, level_idx, visited, ) = kernel_e6cc39a6335a4e44b8106ac466bc07be(_visited_use_dense_22, __frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, G, frontier, level, level_idx, visited, _visited_in_dense_17)
            if _visited_use_dense_22[]
                _visited_use_dense_22 = glam_release!(_visited_use_dense_22, glam_args)
                _frontier_stored_39 = glam_dimension_size(frontier, 0)
                _G_stored_40 = glam_dimension_size(G, 1)
                __frontier_0_est_41 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_0_use_dense_38 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_27, __frontier_0_use_dense_38, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_78e6b831dbdc40e2ace87b7a1f3b2f52(_frontier_stored_39, G, _visited_alt_15, _G_stored_40, __frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_in_dense_17, frontier, level, level_idx, visited, __frontier_0_est_41, __frontier_0_use_dense_38)
                __frontier_0_est_41 = glam_release!(__frontier_0_est_41, glam_args)
                _G_stored_40 = glam_release!(_G_stored_40, glam_args)
                _frontier_stored_39 = glam_release!(_frontier_stored_39, glam_args)
                if __frontier_0_use_dense_38[]
                    __frontier_0_alt_27 = glam_release!(__frontier_0_alt_27, glam_args)
                    __frontier_0_alt_27 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                    (__frontier_0_alt_27, __frontier_0_use_dense_38, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_693d365e31034886b0116228246fb930(frontier, G, _visited_alt_15, __frontier_0_use_dense_38, _frontier_0, _frontier_alt_8, _visited_in_dense_17, level, level_idx, visited, __frontier_0_alt_27, finch_size(frontier, 0), finch_size(G, 1))
                else
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_66182213d6e44f34b2d7615745777395(frontier, G, _visited_alt_15, __frontier_0_alt_27, _frontier_alt_8, _visited_in_dense_17, level, level_idx, visited, _frontier_0, finch_size(frontier, 0), finch_size(G, 1))
                    __frontier_0_use_dense_38 = glam_release!(__frontier_0_use_dense_38, glam_args)
                    __frontier_0_stored_42 = glam_dimension_size(_frontier_0, 0)
                    __frontier_0_use_dense_38 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_27, __frontier_0_use_dense_38, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_fcdc4debb0414e7a9680830678b65f98(__frontier_0_stored_42, _frontier_0, __frontier_0_alt_27, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, __frontier_0_use_dense_38)
                    __frontier_0_stored_42 = glam_release!(__frontier_0_stored_42, glam_args)
                    if __frontier_0_use_dense_38[]
                        __frontier_0_alt_27 = glam_release!(__frontier_0_alt_27, glam_args)
                        __frontier_0_alt_27 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                        (__frontier_0_alt_27, __frontier_0_use_dense_38, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_296b1d332082439da223811b4d3b2137(_frontier_0, __frontier_0_use_dense_38, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, __frontier_0_alt_27, finch_size(_frontier_0, 0))
                    end
                end
                __frontier_0_in_dense_29 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_c002c2653385484683e3bd4473473db5(__frontier_0_use_dense_38, __frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, __frontier_0_in_dense_29)
                __frontier_0_use_dense_38 = glam_release!(__frontier_0_use_dense_38, glam_args)
            else
                _visited_use_dense_22 = glam_release!(_visited_use_dense_22, glam_args)
                _visited_stored_49 = glam_dimension_size(visited, 0)
                _frontier_stored_44 = glam_dimension_size(frontier, 0)
                _G_stored_45 = glam_dimension_size(G, 1)
                __frontier_0_est_46 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_0_use_dense_43 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_27, __frontier_0_use_dense_43, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_eda5355794954faebef61ab4be0358df(_frontier_stored_44, G, visited, _visited_stored_49, _G_stored_45, __frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, frontier, level, level_idx, __frontier_0_est_46, __frontier_0_use_dense_43)
                __frontier_0_est_46 = glam_release!(__frontier_0_est_46, glam_args)
                _G_stored_45 = glam_release!(_G_stored_45, glam_args)
                _frontier_stored_44 = glam_release!(_frontier_stored_44, glam_args)
                _visited_stored_49 = glam_release!(_visited_stored_49, glam_args)
                if __frontier_0_use_dense_43[]
                    __frontier_0_alt_27 = glam_release!(__frontier_0_alt_27, glam_args)
                    __frontier_0_alt_27 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                    (__frontier_0_alt_27, __frontier_0_use_dense_43, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_51390816ae714da0a9d4eed8eaf26454(frontier, G, visited, __frontier_0_use_dense_43, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, level, level_idx, __frontier_0_alt_27, finch_size(frontier, 0), finch_size(G, 1))
                else
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    (__frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_7ee18a9346f44efc9ec1d44cb26a42f6(frontier, G, visited, __frontier_0_alt_27, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, level, level_idx, _frontier_0, finch_size(frontier, 0), finch_size(G, 1))
                    __frontier_0_use_dense_43 = glam_release!(__frontier_0_use_dense_43, glam_args)
                    __frontier_0_stored_47 = glam_dimension_size(_frontier_0, 0)
                    __frontier_0_use_dense_43 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_27, __frontier_0_use_dense_43, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_fcdc4debb0414e7a9680830678b65f98(__frontier_0_stored_47, _frontier_0, __frontier_0_alt_27, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, __frontier_0_use_dense_43)
                    __frontier_0_stored_47 = glam_release!(__frontier_0_stored_47, glam_args)
                    if __frontier_0_use_dense_43[]
                        __frontier_0_alt_27 = glam_release!(__frontier_0_alt_27, glam_args)
                        __frontier_0_alt_27 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                        (__frontier_0_alt_27, __frontier_0_use_dense_43, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_296b1d332082439da223811b4d3b2137(_frontier_0, __frontier_0_use_dense_43, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, __frontier_0_alt_27, finch_size(_frontier_0, 0))
                    end
                end
                __frontier_0_in_dense_29 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_c002c2653385484683e3bd4473473db5(__frontier_0_use_dense_43, __frontier_0_alt_27, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, __frontier_0_in_dense_29)
                __frontier_0_use_dense_43 = glam_release!(__frontier_0_use_dense_43, glam_args)
            end
        end
        if __frontier_0_in_dense_29[]
            __frontier_0_stored_12 = glam_dimension_size(__frontier_0_alt_27, 0)
            _frontier_est_13 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_11 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _frontier_use_dense_11, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_166e84df5fe34850a2ea47a5c4fa130d(__frontier_0_stored_12, _frontier_alt_8, __frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, _frontier_est_13, _frontier_use_dense_11)
            __frontier_0_stored_12 = glam_release!(__frontier_0_stored_12, glam_args)
            _frontier_est_13 = glam_release!(_frontier_est_13, glam_args)
            if _frontier_use_dense_11[]
                _frontier_alt_8 = glam_release!(_frontier_alt_8, glam_args)
                _frontier_alt_8 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_27, 0), ))
                (__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _frontier_use_dense_11, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_473e73bcca904bafaa3d2b37d1cea71a(__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_use_dense_11, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, _frontier_alt_8, finch_size(__frontier_0_alt_27, 0))
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_0_alt_27, 0), ))
                (__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_b3362dd44768415089fd62b8cad768b9(__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, level, level_idx, visited, frontier, finch_size(__frontier_0_alt_27, 0))
                _frontier_use_dense_11 = glam_release!(_frontier_use_dense_11, glam_args)
                _frontier_stored_14 = glam_dimension_size(frontier, 0)
                _frontier_use_dense_11 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _frontier_use_dense_11, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_3b6a7331ea254a26bc0c93e42913e13f(_frontier_stored_14, frontier, __frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, level, level_idx, visited, _frontier_use_dense_11)
                _frontier_stored_14 = glam_release!(_frontier_stored_14, glam_args)
                if _frontier_use_dense_11[]
                    _frontier_alt_8 = glam_release!(_frontier_alt_8, glam_args)
                    _frontier_alt_8 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), ))
                    (__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _frontier_use_dense_11, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_30a240ca7a354c55be68d24c2390e083(frontier, __frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_use_dense_11, _visited_alt_15, _visited_in_dense_17, G, level, level_idx, visited, _frontier_alt_8, finch_size(frontier, 0))
                end
            end
        else
            __frontier_0_stored_12 = glam_dimension_size(_frontier_0, 0)
            _frontier_est_13 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_11 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _frontier_use_dense_11, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_166e84df5fe34850a2ea47a5c4fa130d(__frontier_0_stored_12, _frontier_alt_8, __frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, _frontier_est_13, _frontier_use_dense_11)
            __frontier_0_stored_12 = glam_release!(__frontier_0_stored_12, glam_args)
            _frontier_est_13 = glam_release!(_frontier_est_13, glam_args)
            if _frontier_use_dense_11[]
                _frontier_alt_8 = glam_release!(_frontier_alt_8, glam_args)
                _frontier_alt_8 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                (__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _frontier_use_dense_11, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_74404e3b7ffc4f4cbd43d4a7e7abd861(_frontier_0, __frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_use_dense_11, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, _frontier_alt_8, finch_size(_frontier_0, 0))
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_0, 0), ))
                (__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_ccbaa941119544d79996c4df93916888(_frontier_0, __frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, level, level_idx, visited, frontier, finch_size(_frontier_0, 0))
                _frontier_use_dense_11 = glam_release!(_frontier_use_dense_11, glam_args)
                _frontier_stored_14 = glam_dimension_size(frontier, 0)
                _frontier_use_dense_11 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _frontier_use_dense_11, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_3b6a7331ea254a26bc0c93e42913e13f(_frontier_stored_14, frontier, __frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, level, level_idx, visited, _frontier_use_dense_11)
                _frontier_stored_14 = glam_release!(_frontier_stored_14, glam_args)
                if _frontier_use_dense_11[]
                    _frontier_alt_8 = glam_release!(_frontier_alt_8, glam_args)
                    _frontier_alt_8 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                    (__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _frontier_use_dense_11, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_74404e3b7ffc4f4cbd43d4a7e7abd861(_frontier_0, __frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_use_dense_11, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, _frontier_alt_8, finch_size(_frontier_0, 0))
                end
            end
        end
        _frontier_in_dense_10 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _frontier_in_dense_10, _frontier_use_dense_11, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, ) = kernel_91f7eccf2d7c420d91bf0e846e7cb959(_frontier_use_dense_11, level_idx, __frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _visited_alt_15, _visited_in_dense_17, G, frontier, level, visited, _frontier_in_dense_10)
        if _frontier_use_dense_11[]
            _frontier_use_dense_11 = glam_release!(_frontier_use_dense_11, glam_args)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _frontier_in_dense_10, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, nonempty, visited, ) = kernel_aaeb2afedeaa4dce9252472b3f493132(_frontier_alt_8, __frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_in_dense_10, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, visited, nonempty, finch_size(_frontier_alt_8, 0))
        else
            _frontier_use_dense_11 = glam_release!(_frontier_use_dense_11, glam_args)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _frontier_in_dense_10, _visited_alt_15, _visited_in_dense_17, G, frontier, level, level_idx, nonempty, visited, ) = kernel_6fc8a05861824efa8c9eb8de688f35b2(frontier, __frontier_0_alt_27, __frontier_0_in_dense_29, _frontier_0, _frontier_alt_8, _frontier_in_dense_10, _visited_alt_15, _visited_in_dense_17, G, level, level_idx, visited, nonempty, finch_size(frontier, 0))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    __frontier_0_alt_27 = glam_release!(__frontier_0_alt_27, glam_args)
    _frontier_0 = glam_release!(_frontier_0, glam_args)
    _frontier_alt_8 = glam_release!(_frontier_alt_8, glam_args)
    _visited_alt_15 = glam_release!(_visited_alt_15, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    visited = glam_release!(visited, glam_args)
    if _frontier_in_dense_10[]
        _frontier_in_dense_10 = glam_release!(_frontier_in_dense_10, glam_args)
    else
        _frontier_in_dense_10 = glam_release!(_frontier_in_dense_10, glam_args)
    end
    if _visited_in_dense_17[]
        _visited_in_dense_17 = glam_release!(_visited_in_dense_17, glam_args)
    else
        _visited_in_dense_17 = glam_release!(_visited_in_dense_17, glam_args)
    end
    if __frontier_0_in_dense_29[]
        __frontier_0_in_dense_29 = glam_release!(__frontier_0_in_dense_29, glam_args)
    else
        __frontier_0_in_dense_29 = glam_release!(__frontier_0_in_dense_29, glam_args)
    end
    return (level, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = bfs(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
