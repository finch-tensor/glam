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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1952 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1952, G, source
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#1953 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1953, G, frontier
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #init_arg#1954 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1954, G, frontier, level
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#1955 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1955, G, frontier, level, level_idx, nonempty, visited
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #init_arg#1967 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1959_stored#1961, #G_T#1959, #G_stored#1962, #frontier#1951, #init_arg#1967, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_5241d89e3e0346119fe83efee4d00831(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := finch_size(v0,0)
        return v1,v2,v3,v4,v10,v5,v0,v6,v7,v8,v9
    end
end)

# block kernel 5
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#1968 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#1974 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1959_stored#1961, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #frontier_in_dense#1968, #init_arg#1974, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_3ad1fd95d2e74981b37fa89fad95077c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := false
        v12[] := finch_size(v0,0)
        return v1,v2,v3,v4,v5,v11,v12,v6,v7,v8,v9,v10,v0
    end
end)

# block kernel 6
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1968 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#1986 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1959_stored#1961, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #frontier_in_dense#1968, #init_arg#1986, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_1fd636d2b6f5436a911a6e8cbec303b9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := false
        v14[] := finch_size(v0,0)
        return v1,v2,v3,v0,v4,v5,v14,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 7
# arguments: ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1968 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #frontier_in_dense#1968, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bcbb9c7f33ec401a8c787da2d6286a69(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := false
        return v0,v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 8
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_8d5855f2f6b347329b0292ff5248594e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        for v24 = 1:v14
            v0[v24] |= (v1[v24] * v2[])
        end
        return v3,v4,v5,v6,v7,v1,v8,v9,v10,v11,v0,v2,v12
    end
end)

# block kernel 9
# arguments: #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_use_dense#1976 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_use_dense#1976, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
    Finch.@finch_kernel function kernel_153cbf531e6b4c8186ef5746e55b7d93(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        for v24 = 1:v14
            v0[v24] |= v1[v24]
        end
        v12[] := true
        return v2,v3,v4,v5,v6,v1,v0,v12,v7,v8,v9,v10,v11
    end
end)

# block kernel 10
# arguments: #visited_stored#1977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_est#1978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_use_dense#1976 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_use_dense#1976, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5cb43f85e7ee4367bf45f69589579add(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min((v0[] + max(finch_size(v1,0),1)),finch_size(v2,0))
        v14[] := (v13[] > (0.1 * finch_size(v2,0)))
        return v3,v4,v5,v6,v7,v1,v2,v14,v8,v9,v10,v11,v12
    end
end)

# block kernel 11
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_use_dense#1976 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_use_dense#1976, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_578b737b23c44506bc3fbbe465c067df(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v24 = 1:v13
            v12[v24] <<Finch.initwrite(false)>>= Finch.or(v0[v24],v1[v24])
        end
        return v2,v3,v4,v5,v6,v1,v12,v7,v8,v9,v10,v11,v0
    end
end)

# block kernel 12
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = 1
    Finch.@finch_kernel function kernel_5d75b70857614309acac78ce75178b03(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        for v23 = 1:v13
            if !isequal(v1[v23],false)
                v0[v23] |= v1[v23]
            end
        end
        return v2,v3,v4,v5,v6,v1,v7,v8,v9,v10,v11,v0
    end
end)

# block kernel 13
# arguments: #visited_stored#1979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#1976 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_use_dense#1976, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2783ed144323445eb1d3bcf6be0df0e0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v13,v9,v10,v11,v12,v1
    end
end)

# block kernel 14
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_use_dense#1976 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_use_dense#1976, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_62000c5d94dc4c63981fa58f5404ba29(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v24 = 1:v13
            v12[v24] <<Finch.initwrite(false)>>= v0[v24]
        end
        return v1,v2,v3,v4,v5,v6,v12,v7,v8,v9,v10,v11,v0
    end
end)

# block kernel 15
# arguments: #visited_use_dense#1976 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, #visited_use_dense#1976, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e46d6e2305f24cb4ad5fb6f25217795b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v13,v0,v8,v9,v10,v11,v12
    end
end)

# block kernel 16
# arguments: #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#1960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#1963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#1964 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#1965 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #push_pull_condition#1965, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a5b31152d9f246d5937a19270949a403(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v15[] := (max(min(v2[],finch_size(v4,0)),1) * max(min(finch_size(v0,0),v5[]),1))
        v16[] := (v14[] <= v15[])
        return v3,v6,v1,v5,v7,v8,v16,v0,v9,v4,v10,v11,v12,v13
    end
end)

# block kernel 17
# arguments: #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_est#1990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#1988 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#1988, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c8555bb54b674c828d8d9efddcb7cab0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1)),finch_size(v4,0))
        v15[] := (v14[] > (0.1 * finch_size(v4,0)))
        return v5,v4,v15,v1,v6,v7,v2,v0,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 18
# arguments: #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#1988 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#2657 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#1988, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.ShortCircuitScalar{false, Bool}()
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_9371c325445640eb863cfd5fd10248b9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= false
        for v26 = 1:v16
            if isequal(v2[v26],false)
                v14 .= false
                for v27 = 1:v15
                    v14[] |= Finch.and(Finch.and(v0[v27],v1[v27,v26]),!(v2[v26]))
                end
                v13[v26] |= v14[]
            end
        end
        return v3,v13,v4,v1,v5,v6,v0,v2,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 19
# arguments: #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#2701 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.ShortCircuitScalar{false, Bool}()
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_ebc2e0dab0f645419d4a3a153ccc5e4c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= false
        for v25 = 1:v15
            if isequal(v2[v25],false)
                v13 .= false
                for v26 = 1:v14
                    v13[] |= Finch.and(Finch.and(v0[v26],v1[v26,v25]),!(v2[v25]))
                end
                if !isequal(v13[],false)
                    v12[v25] |= v13[]
                end
            end
        end
        return v3,v4,v1,v5,v12,v0,v2,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 20
# arguments: ##frontier#1951_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_use_dense#1988 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#1988, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_be743ada92174b27931b6e0cdb68fd59(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v14,v4,v5,v1,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 21
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#1988 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#1988, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_4a122df0aa6c46d1a7be98b49bedee1e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v25 = 1:v14
            v13[v25] <<Finch.initwrite(false)>>= v0[v25]
        end
        return v1,v13,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 22
# arguments: ##frontier#1951_use_dense#1988 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c5ce68bb0e304aeaad514d7a67166aaa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 23
# arguments: #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#1993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_est#1994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#1992 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#1992, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_eadf69e796364f5dafe19782b7015bbd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1)),finch_size(v4,0))
        v15[] := (v14[] > (0.1 * finch_size(v4,0)))
        return v5,v4,v15,v6,v7,v8,v0,v2,v9,v1,v10,v11,v12,v13
    end
end)

# block kernel 24
# arguments: #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#1992 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#1992, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_818336eb739144af90369b56abe7a527(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= false
        for v25 = 1:v14
            if !isequal(v0[v25],false)
                for v26 = 1:v16
                    v13[v26] |= Finch.and(Finch.and(v0[v25],v1[v26,v25]),!(v2[v26]))
                end
            end
        end
        return v3,v13,v4,v5,v6,v7,v0,v2,v8,v1,v9,v10,v11,v12
    end
end)

# block kernel 25
# arguments: #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_fc6bcef11a98479f94ec4565a038d3a0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v12 .= false
        for v24 = 1:v13
            if !isequal(v0[v24],false)
                for v25 = 1:v15
                    if !isequal(Finch.and(Finch.and(v0[v24],v1[v25,v24]),!(v2[v25])),false)
                        v12[v25] |= Finch.and(Finch.and(v0[v24],v1[v25,v24]),!(v2[v25]))
                    end
                end
            end
        end
        return v3,v4,v5,v6,v12,v0,v2,v7,v1,v8,v9,v10,v11
    end
end)

# block kernel 26
# arguments: ##frontier#1951_stored#1995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_use_dense#1992 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#1992, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_be743ada92174b27931b6e0cdb68fd59

# block kernel 27
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#1992 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#1992, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_4a122df0aa6c46d1a7be98b49bedee1e

# block kernel 28
# arguments: ##frontier#1951_use_dense#1992 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_c5ce68bb0e304aeaad514d7a67166aaa

# block kernel 29
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#1960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#1963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#1964 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#1965 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #push_pull_condition#1965, #visited_alt#1973, #visited_in_dense#1975, #visited_stored#2024, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_96cce520e2124788a8d859cbf3a145af(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15[] := (max(min((finch_size(v0,0) - v1[]),finch_size(v2,0)),1) * max(min(v3[],v4[]),1))
        v16[] := (max(min(v3[],finch_size(v5,0)),1) * max(min((finch_size(v0,0) - v1[]),v6[]),1))
        v17[] := (v15[] <= v16[])
        return v4,v7,v2,v6,v8,v9,v17,v10,v11,v1,v5,v12,v13,v14,v0
    end
end)

# block kernel 30
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1951_est#1998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#1996 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#1996, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0818900641d443b1bd4d1156390a3aaa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min((max(min((finch_size(v0,0) - v1[]),finch_size(v2,0)),1) * max(min(finch_size(v3,0),v4[]),1)),finch_size(v5,0))
        v16[] := (v15[] > (0.1 * finch_size(v5,0)))
        return v6,v5,v16,v2,v7,v8,v3,v9,v10,v11,v12,v13,v14,v0
    end
end)

# block kernel 31
# arguments: #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#1996 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#3202 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#1996, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.ShortCircuitScalar{false, Bool}()
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_76781746a56241959ac20a2988b13035(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= false
        for v26 = 1:v16
            if isequal(v2[v26],false)
                v14 .= false
                for v27 = 1:v15
                    v14[] |= Finch.and(Finch.and(v0[v27],v1[v27,v26]),!(v2[v26]))
                end
                v13[v26] |= v14[]
            end
        end
        return v3,v13,v4,v1,v5,v6,v0,v7,v8,v9,v10,v11,v12,v2
    end
end)

# block kernel 32
# arguments: #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#3246 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.ShortCircuitScalar{false, Bool}()
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_0802a8c1bd3443f2953126254ecc074e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= false
        for v25 = 1:v15
            if isequal(v2[v25],false)
                v13 .= false
                for v26 = 1:v14
                    v13[] |= Finch.and(Finch.and(v0[v26],v1[v26,v25]),!(v2[v25]))
                end
                if !isequal(v13[],false)
                    v12[v25] |= v13[]
                end
            end
        end
        return v3,v4,v1,v5,v12,v0,v6,v7,v8,v9,v10,v11,v2
    end
end)

# block kernel 33
# arguments: ##frontier#1951_stored#1999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_use_dense#1996 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#1996, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_be743ada92174b27931b6e0cdb68fd59

# block kernel 34
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#1996 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#1996, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_4a122df0aa6c46d1a7be98b49bedee1e

# block kernel 35
# arguments: ##frontier#1951_use_dense#1996 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_c5ce68bb0e304aeaad514d7a67166aaa

# block kernel 36
# arguments: #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2001 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1951_est#2002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#2000 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2000, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8d70adf1d85148e3a9addace7a2a7195(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min((finch_size(v2,0) - v3[]),v4[]),1)),finch_size(v5,0))
        v16[] := (v15[] > (0.1 * finch_size(v5,0)))
        return v6,v5,v16,v7,v8,v9,v0,v10,v11,v1,v12,v13,v14,v2
    end
end)

# block kernel 37
# arguments: #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#2000 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2000, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_430c9970450c41f4b29eb986fac6a1d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= false
        for v25 = 1:v14
            if !isequal(v0[v25],false)
                for v26 = 1:v16
                    v13[v26] |= Finch.and(Finch.and(v0[v25],v1[v26,v25]),!(v2[Finch.follow(v26)]))
                end
            end
        end
        return v3,v13,v4,v5,v6,v7,v0,v8,v9,v1,v10,v11,v12,v2
    end
end)

# block kernel 38
# arguments: #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_1de39fa42c364d8e81d3b1c02b7ebec7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v12 .= false
        for v24 = 1:v13
            if !isequal(v0[v24],false)
                for v25 = 1:v15
                    if !isequal(Finch.and(Finch.and(v0[v24],v1[v25,v24]),!(v2[Finch.follow(v25)])),false)
                        v12[v25] |= Finch.and(Finch.and(v0[v24],v1[v25,v24]),!(v2[Finch.follow(v25)]))
                    end
                end
            end
        end
        return v3,v4,v5,v6,v12,v0,v7,v8,v1,v9,v10,v11,v2
    end
end)

# block kernel 39
# arguments: ##frontier#1951_stored#2003 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_use_dense#2000 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2000, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_be743ada92174b27931b6e0cdb68fd59

# block kernel 40
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#2000 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2000, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_4a122df0aa6c46d1a7be98b49bedee1e

# block kernel 41
# arguments: ##frontier#1951_use_dense#2000 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_c5ce68bb0e304aeaad514d7a67166aaa

# block kernel 42
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_d48b7b0c500d4649a471e0dcb4048aec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        for v24 = 1:v14
            v0[v24] |= (v1[v24] * v2[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v0,v2,v12
    end
end)

# block kernel 43
# arguments: #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_use_dense#1980 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_use_dense#1980, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
    Finch.@finch_kernel function kernel_7b94d8c8c17649f8a300a3b1f22676f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        for v24 = 1:v14
            v0[v24] |= v1[v24]
        end
        v12[] := true
        return v2,v3,v4,v5,v6,v7,v0,v12,v8,v1,v9,v10,v11
    end
end)

# block kernel 44
# arguments: #visited_stored#1982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#1981 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_est#1983 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_use_dense#1980 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_use_dense#1980, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_077923737aa4419faafcb4851d927187(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min((v0[] + max(v1[],1)),finch_size(v2,0))
        v15[] := (v14[] > (0.1 * finch_size(v2,0)))
        return v3,v4,v5,v6,v7,v8,v2,v15,v9,v10,v11,v12,v13
    end
end)

# block kernel 45
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_use_dense#1980 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_use_dense#1980, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_7da0ecb2d0a44070ae47e5ae88f1e949(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v24 = 1:v13
            v12[v24] <<Finch.initwrite(false)>>= Finch.or(v0[v24],v1[v24])
        end
        return v2,v3,v4,v5,v6,v7,v12,v8,v9,v1,v10,v11,v0
    end
end)

# block kernel 46
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = 1
    Finch.@finch_kernel function kernel_c93234905b554b269433b11c4d11a326(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        for v23 = 1:v13
            if !isequal(v1[v23],false)
                v0[v23] |= v1[v23]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v0
    end
end)

# block kernel 47
# arguments: #visited_stored#1984 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#1980 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_use_dense#1980, G, frontier, level, level_idx, visited
# reuses kernel_2783ed144323445eb1d3bcf6be0df0e0

# block kernel 48
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_use_dense#1980 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_use_dense#1980, G, frontier, level, level_idx, visited
# reuses kernel_62000c5d94dc4c63981fa58f5404ba29

# block kernel 49
# arguments: #visited_use_dense#1980 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, #visited_use_dense#1980, G, frontier, level, level_idx, visited
# reuses kernel_e46d6e2305f24cb4ad5fb6f25217795b

# block kernel 50
# arguments: #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#1960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#1963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#1964 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#1965 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #push_pull_condition#1965, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_a5b31152d9f246d5937a19270949a403

# block kernel 51
# arguments: #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#2005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1959_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_est#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#2004 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2004, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d71ddb29e89c47ab8afdcab6d70e867f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1)),finch_size(v4,0))
        v16[] := (v15[] > (0.1 * finch_size(v4,0)))
        return v5,v4,v16,v1,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 52
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#2004 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#4018 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2004, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.ShortCircuitScalar{false, Bool}()
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_47316f65f11a45779af11b17f008c416(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= false
        for v26 = 1:v16
            if isequal(v2[v26],false)
                v14 .= false
                for v27 = 1:v15
                    v14[] |= Finch.and(Finch.and(v0[Finch.follow(v27)],v1[v27,v26]),!(v2[v26]))
                end
                v13[v26] |= v14[]
            end
        end
        return v3,v13,v4,v1,v5,v6,v7,v2,v8,v9,v0,v10,v11,v12
    end
end)

# block kernel 53
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#4062 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.ShortCircuitScalar{false, Bool}()
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_2361149762ed40a6bce28b5e4faa9d38(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= false
        for v25 = 1:v15
            if isequal(v2[v25],false)
                v13 .= false
                for v26 = 1:v14
                    v13[] |= Finch.and(Finch.and(v0[Finch.follow(v26)],v1[v26,v25]),!(v2[v25]))
                end
                if !isequal(v13[],false)
                    v12[v25] |= v13[]
                end
            end
        end
        return v3,v4,v1,v5,v12,v6,v2,v7,v8,v0,v9,v10,v11
    end
end)

# block kernel 54
# arguments: ##frontier#1951_stored#2008 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_use_dense#2004 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2004, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_be743ada92174b27931b6e0cdb68fd59

# block kernel 55
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#2004 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2004, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_4a122df0aa6c46d1a7be98b49bedee1e

# block kernel 56
# arguments: ##frontier#1951_use_dense#2004 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_c5ce68bb0e304aeaad514d7a67166aaa

# block kernel 57
# arguments: #frontier_stored#2010 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_est#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#2009 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2009, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0962ab97bffa4e42a7d60e751c96cd2c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min((max(min(v0[],finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1)),finch_size(v4,0))
        v16[] := (v15[] > (0.1 * finch_size(v4,0)))
        return v5,v4,v16,v6,v7,v8,v9,v2,v10,v1,v11,v12,v13,v14
    end
end)

# block kernel 58
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#2009 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2009, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_87f49459359f4609a5f2620443aaa4c3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= false
        for v25 = 1:v14
            if !isequal(v0[v25],false)
                for v26 = 1:v16
                    v13[v26] |= Finch.and(Finch.and(v0[v25],v1[v26,v25]),!(v2[v26]))
                end
            end
        end
        return v3,v13,v4,v5,v6,v7,v8,v2,v9,v1,v0,v10,v11,v12
    end
end)

# block kernel 59
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_346f738eaf2f400c964b09ff7d8d3d37(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v12 .= false
        for v24 = 1:v13
            if !isequal(v0[v24],false)
                for v25 = 1:v15
                    if !isequal(Finch.and(Finch.and(v0[v24],v1[v25,v24]),!(v2[v25])),false)
                        v12[v25] |= Finch.and(Finch.and(v0[v24],v1[v25,v24]),!(v2[v25]))
                    end
                end
            end
        end
        return v3,v4,v5,v6,v12,v7,v2,v8,v1,v0,v9,v10,v11
    end
end)

# block kernel 60
# arguments: ##frontier#1951_stored#2013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_use_dense#2009 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2009, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_be743ada92174b27931b6e0cdb68fd59

# block kernel 61
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#2009 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2009, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_4a122df0aa6c46d1a7be98b49bedee1e

# block kernel 62
# arguments: ##frontier#1951_use_dense#2009 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_c5ce68bb0e304aeaad514d7a67166aaa

# block kernel 63
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#1960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#1963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#1964 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#1965 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #push_pull_condition#1965, #visited_alt#1973, #visited_in_dense#1975, #visited_stored#2025, G, frontier, level, level_idx, visited
# reuses kernel_96cce520e2124788a8d859cbf3a145af

# block kernel 64
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#2015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1959_stored#2016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1951_est#2017 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#2014 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2014, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5c10e26540cd483685f04f031e0490e5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((max(min((finch_size(v0,0) - v1[]),finch_size(v2,0)),1) * max(min(v3[],v4[]),1)),finch_size(v5,0))
        v17[] := (v16[] > (0.1 * finch_size(v5,0)))
        return v6,v5,v17,v2,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

# block kernel 65
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#2014 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#4567 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2014, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.ShortCircuitScalar{false, Bool}()
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_50e8db0523fa4a4ea1e041c370e802ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= false
        for v26 = 1:v16
            if isequal(v2[v26],false)
                v14 .= false
                for v27 = 1:v15
                    v14[] |= Finch.and(Finch.and(v0[Finch.follow(v27)],v1[v27,v26]),!(v2[v26]))
                end
                v13[v26] |= v14[]
            end
        end
        return v3,v13,v4,v1,v5,v6,v7,v8,v9,v10,v0,v11,v12,v2
    end
end)

# block kernel 66
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#4611 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.ShortCircuitScalar{false, Bool}()
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_e6b673a5ca274c35aacfe28fc4033e55(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= false
        for v25 = 1:v15
            if isequal(v2[v25],false)
                v13 .= false
                for v26 = 1:v14
                    v13[] |= Finch.and(Finch.and(v0[Finch.follow(v26)],v1[v26,v25]),!(v2[v25]))
                end
                if !isequal(v13[],false)
                    v12[v25] |= v13[]
                end
            end
        end
        return v3,v4,v1,v5,v12,v6,v7,v8,v9,v0,v10,v11,v2
    end
end)

# block kernel 67
# arguments: ##frontier#1951_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_use_dense#2014 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2014, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_be743ada92174b27931b6e0cdb68fd59

# block kernel 68
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#2014 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2014, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_4a122df0aa6c46d1a7be98b49bedee1e

# block kernel 69
# arguments: ##frontier#1951_use_dense#2014 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_c5ce68bb0e304aeaad514d7a67166aaa

# block kernel 70
# arguments: #frontier_stored#2020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2021 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1951_est#2022 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#2019 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2019, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1168956aaec14189aaf418212e082778(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((max(min(v0[],finch_size(v1,0)),1) * max(min((finch_size(v2,0) - v3[]),v4[]),1)),finch_size(v5,0))
        v17[] := (v16[] > (0.1 * finch_size(v5,0)))
        return v6,v5,v17,v7,v8,v9,v10,v11,v12,v1,v13,v14,v15,v2
    end
end)

# block kernel 71
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#2019 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2019, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_5e956972d0f54c78846bf5a6baf20497(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= false
        for v25 = 1:v14
            if !isequal(v0[v25],false)
                for v26 = 1:v16
                    v13[v26] |= Finch.and(Finch.and(v0[v25],v1[v26,v25]),!(v2[Finch.follow(v26)]))
                end
            end
        end
        return v3,v13,v4,v5,v6,v7,v8,v9,v10,v1,v0,v11,v12,v2
    end
end)

# block kernel 72
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_7de56813dddb4b70a54d418dbfe27e3c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v12 .= false
        for v24 = 1:v13
            if !isequal(v0[v24],false)
                for v25 = 1:v15
                    if !isequal(Finch.and(Finch.and(v0[v24],v1[v25,v24]),!(v2[Finch.follow(v25)])),false)
                        v12[v25] |= Finch.and(Finch.and(v0[v24],v1[v25,v24]),!(v2[Finch.follow(v25)]))
                    end
                end
            end
        end
        return v3,v4,v5,v6,v12,v7,v8,v9,v1,v0,v10,v11,v2
    end
end)

# block kernel 73
# arguments: ##frontier#1951_stored#2023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_use_dense#2019 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2019, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_be743ada92174b27931b6e0cdb68fd59

# block kernel 74
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#2019 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_use_dense#2019, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_4a122df0aa6c46d1a7be98b49bedee1e

# block kernel 75
# arguments: ##frontier#1951_use_dense#2019 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_c5ce68bb0e304aeaad514d7a67166aaa

# block kernel 76
# arguments: ##frontier#1951_stored#1970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_est#1971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#1969 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #frontier_use_dense#1969, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aeae13e0bf474189ab6e8dc3d554bb6d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(max(v0[],1),finch_size(v1,0))
        v16[] := (v15[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v1,v16,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 77
# arguments: ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#1969 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #frontier_use_dense#1969, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_a1cfe65c42824e328e08e11d9da1dbd5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v26 = 1:v15
            v14[v26] <<Finch.initwrite(false)>>= v0[v26]
        end
        return v1,v0,v2,v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 78
# arguments: ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_65d72ca281514944935661052e166975(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v25 = 1:v14
            if !isequal(v0[v25],false)
                v13[v25] <<Finch.initwrite(false)>>= v0[v25]
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v13,v10,v11,v12
    end
end)

# block kernel 79
# arguments: #frontier_stored#1972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#1969 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #frontier_use_dense#1969, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2ec4048aa5f642788a4ff8d303a05af5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v1,v12,v13,v14
    end
end)

# block kernel 80
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#1969 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #frontier_use_dense#1969, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_21da3800123c481ba0bdfdd5d35e71fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v26 = 1:v15
            v14[v26] <<Finch.initwrite(false)>>= v0[v26]
        end
        return v1,v2,v3,v4,v5,v6,v14,v7,v8,v9,v10,v0,v11,v12,v13
    end
end)

# block kernel 81
# arguments: ##frontier#1951_stored#1970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_est#1971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#1969 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #frontier_use_dense#1969, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_aeae13e0bf474189ab6e8dc3d554bb6d

# block kernel 82
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#1969 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #frontier_use_dense#1969, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_a83763b6c24340d18d48361cb7e67cb5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v26 = 1:v15
            v14[v26] <<Finch.initwrite(false)>>= v0[v26]
        end
        return v1,v2,v3,v4,v5,v0,v14,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 83
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_65194c908b384539beb32b15f03fc93e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v25 = 1:v14
            if !isequal(v0[v25],false)
                v13[v25] <<Finch.initwrite(false)>>= v0[v25]
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v13,v10,v11,v12
    end
end)

# block kernel 84
# arguments: #frontier_stored#1972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#1969 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #frontier_use_dense#1969, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_2ec4048aa5f642788a4ff8d303a05af5

# block kernel 85
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#1969 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #frontier_use_dense#1969, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
# reuses kernel_a83763b6c24340d18d48361cb7e67cb5

# block kernel 86
# arguments: #frontier_use_dense#1969 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1968 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #frontier_in_dense#1968, #frontier_use_dense#1969, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a635a374272f4fa0a1c1d478f6ba6d53(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v15,v0,v9,v10,v11,v12,v13,v1,v14
    end
end)

# block kernel 87
# arguments: #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1968 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #frontier_in_dense#1968, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
    Finch.@finch_kernel function kernel_06390756b94346bb8354d5bb25f7e5ea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v27 = 1:v16
            v15[] |= v0[v27]
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v15,v14
    end
end)

# block kernel 88
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1959_stored#1961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1985 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1959 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1968 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1973 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1959_stored#1961, ##frontier#1951_alt#1985, ##frontier#1951_in_dense#1987, #G_T#1959, #G_stored#1962, #frontier#1951, #frontier_alt#1966, #frontier_in_dense#1968, #visited_alt#1973, #visited_in_dense#1975, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
    Finch.@finch_kernel function kernel_03a886701c6f48a0a0366f30e4a34afa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v27 = 1:v16
            v15[] |= v0[v27]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v15,v14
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
    local _init_arg_1952, frontier, _init_arg_1953, level, _init_arg_1954, visited, level_idx, nonempty, _init_arg_1955, _frontier_1951, _G_T_1959, _G_stored_1962, __G_T_1959_stored_1961, _init_arg_1967, _frontier_alt_1966, _frontier_in_dense_1968, _init_arg_1974, _visited_alt_1973, _visited_in_dense_1975, _init_arg_1986, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _visited_use_dense_1976, _visited_stored_1977, _visited_est_1978, _visited_stored_1979, _frontier_stored_1960, _push_pull_cost_1963, _push_pull_cost_1964, _push_pull_condition_1965, __G_T_1959_stored_1989, __frontier_1951_est_1990, __frontier_1951_use_dense_1988, _short_circuit_2657, _short_circuit_2701, __frontier_1951_stored_1991, _G_stored_1993, __frontier_1951_est_1994, __frontier_1951_use_dense_1992, __frontier_1951_stored_1995, _visited_stored_2024, __G_T_1959_stored_1997, __frontier_1951_est_1998, __frontier_1951_use_dense_1996, _short_circuit_3202, _short_circuit_3246, __frontier_1951_stored_1999, _G_stored_2001, __frontier_1951_est_2002, __frontier_1951_use_dense_2000, __frontier_1951_stored_2003, _visited_use_dense_1980, _frontier_stored_1981, _visited_stored_1982, _visited_est_1983, _visited_stored_1984, _frontier_stored_2005, __G_T_1959_stored_2006, __frontier_1951_est_2007, __frontier_1951_use_dense_2004, _short_circuit_4018, _short_circuit_4062, __frontier_1951_stored_2008, _frontier_stored_2010, _G_stored_2011, __frontier_1951_est_2012, __frontier_1951_use_dense_2009, __frontier_1951_stored_2013, _visited_stored_2025, _frontier_stored_2015, __G_T_1959_stored_2016, __frontier_1951_est_2017, __frontier_1951_use_dense_2014, _short_circuit_4567, _short_circuit_4611, __frontier_1951_stored_2018, _frontier_stored_2020, _G_stored_2021, __frontier_1951_est_2022, __frontier_1951_use_dense_2019, __frontier_1951_stored_2023, __frontier_1951_stored_1970, _frontier_est_1971, _frontier_use_dense_1969, _frontier_stored_1972
    glam_args = (G, source, )
    _init_arg_1952 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1952, G, source, ) = kernel_f05c3d4170aa484dbc1afaff63504629(G, source, _init_arg_1952)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1952[]))), Int(_init_arg_1952[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1952[])), Finch.PlusOneVector(Int64[])))
    _init_arg_1952 = glam_release!(_init_arg_1952, glam_args)
    _init_arg_1953 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1953, G, frontier, ) = kernel_d5efd29dfb2c4035812a0a5d6bd5cd64(frontier, source, G, _init_arg_1953)
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_1953[]))), Int(_init_arg_1953[])))
    _init_arg_1953 = glam_release!(_init_arg_1953, glam_args)
    _init_arg_1954 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1954, G, frontier, level, ) = kernel_d973a7ccd5174fee8f85d6665b99dbc7(G, frontier, level, _init_arg_1954)
    visited = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1954[]))), Int(_init_arg_1954[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1954[])), Finch.PlusOneVector(Int64[])))
    _init_arg_1954 = glam_release!(_init_arg_1954, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_1955 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1955, G, frontier, level, level_idx, nonempty, visited, ) = kernel_770ce05fae9d4182a83c5241a7b091f9(frontier, G, level, visited, level_idx, nonempty, _init_arg_1955)
    _frontier_1951 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1955[]))), Int(_init_arg_1955[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1955[])), Finch.PlusOneVector(Int64[])))
    _init_arg_1955 = glam_release!(_init_arg_1955, glam_args)
    _G_T_1959 = glam_transpose(G, (1, 0,))
    _G_stored_1962 = glam_dimension_size(G, 1)
    __G_T_1959_stored_1961 = glam_dimension_size(_G_T_1959, 1)
    _init_arg_1967 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_1959_stored_1961, _G_T_1959, _G_stored_1962, _frontier_1951, _init_arg_1967, G, frontier, level, level_idx, nonempty, visited, ) = kernel_5241d89e3e0346119fe83efee4d00831(frontier, __G_T_1959_stored_1961, _G_T_1959, _G_stored_1962, _frontier_1951, G, level, level_idx, nonempty, visited, _init_arg_1967)
    _frontier_alt_1966 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1967[]))), Int(_init_arg_1967[])))
    _init_arg_1967 = glam_release!(_init_arg_1967, glam_args)
    _frontier_in_dense_1968 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_1974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_1959_stored_1961, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _frontier_in_dense_1968, _init_arg_1974, G, frontier, level, level_idx, nonempty, visited, ) = kernel_3ad1fd95d2e74981b37fa89fad95077c(visited, __G_T_1959_stored_1961, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, G, frontier, level, level_idx, nonempty, _frontier_in_dense_1968, _init_arg_1974)
    _visited_alt_1973 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1974[]))), Int(_init_arg_1974[])))
    _init_arg_1974 = glam_release!(_init_arg_1974, glam_args)
    _visited_in_dense_1975 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_1986 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_1959_stored_1961, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _frontier_in_dense_1968, _init_arg_1986, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, nonempty, visited, ) = kernel_1fd636d2b6f5436a911a6e8cbec303b9(_frontier_1951, __G_T_1959_stored_1961, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _frontier_in_dense_1968, _visited_alt_1973, G, frontier, level, level_idx, nonempty, visited, _visited_in_dense_1975, _init_arg_1986)
    __frontier_1951_alt_1985 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1986[]))), Int(_init_arg_1986[])))
    _init_arg_1986 = glam_release!(_init_arg_1986, glam_args)
    __frontier_1951_in_dense_1987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _frontier_in_dense_1968, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, nonempty, visited, ) = kernel_bcbb9c7f33ec401a8c787da2d6286a69(__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _frontier_in_dense_1968, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, nonempty, visited, __frontier_1951_in_dense_1987)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_1951_in_dense_1987 = glam_release!(__frontier_1951_in_dense_1987, glam_args)
        if _frontier_in_dense_1968[]
            _frontier_in_dense_1968 = glam_release!(_frontier_in_dense_1968, glam_args)
            (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_8d5855f2f6b347329b0292ff5248594e(level, _frontier_alt_1966, level_idx, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _visited_alt_1973, _visited_in_dense_1975, G, frontier, visited, finch_size(_frontier_alt_1966, 0))
            if _visited_in_dense_1975[]
                _visited_in_dense_1975 = glam_release!(_visited_in_dense_1975, glam_args)
                _visited_use_dense_1976 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_use_dense_1976, G, frontier, level, level_idx, visited, ) = kernel_153cbf531e6b4c8186ef5746e55b7d93(_visited_alt_1973, _frontier_alt_1966, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, G, frontier, level, level_idx, visited, _visited_use_dense_1976, finch_size(_frontier_alt_1966, 0))
            else
                _visited_in_dense_1975 = glam_release!(_visited_in_dense_1975, glam_args)
                _visited_stored_1977 = glam_dimension_size(visited, 0)
                _visited_est_1978 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _visited_use_dense_1976 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_use_dense_1976, G, frontier, level, level_idx, visited, ) = kernel_5cb43f85e7ee4367bf45f69589579add(_visited_stored_1977, _frontier_alt_1966, _visited_alt_1973, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, G, frontier, level, level_idx, visited, _visited_est_1978, _visited_use_dense_1976)
                _visited_est_1978 = glam_release!(_visited_est_1978, glam_args)
                _visited_stored_1977 = glam_release!(_visited_stored_1977, glam_args)
                if _visited_use_dense_1976[]
                    _visited_alt_1973 = glam_release!(_visited_alt_1973, glam_args)
                    _visited_alt_1973 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), ))
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_use_dense_1976, G, frontier, level, level_idx, visited, ) = kernel_578b737b23c44506bc3fbbe465c067df(visited, _frontier_alt_1966, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _visited_use_dense_1976, G, frontier, level, level_idx, _visited_alt_1973, finch_size(visited, 0))
                else
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, G, frontier, level, level_idx, visited, ) = kernel_5d75b70857614309acac78ce75178b03(visited, _frontier_alt_1966, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _visited_alt_1973, G, frontier, level, level_idx, finch_size(_frontier_alt_1966, 0))
                    _visited_use_dense_1976 = glam_release!(_visited_use_dense_1976, glam_args)
                    _visited_stored_1979 = glam_dimension_size(visited, 0)
                    _visited_use_dense_1976 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_use_dense_1976, G, frontier, level, level_idx, visited, ) = kernel_2783ed144323445eb1d3bcf6be0df0e0(_visited_stored_1979, visited, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, G, frontier, level, level_idx, _visited_use_dense_1976)
                    _visited_stored_1979 = glam_release!(_visited_stored_1979, glam_args)
                    if _visited_use_dense_1976[]
                        _visited_alt_1973 = glam_release!(_visited_alt_1973, glam_args)
                        _visited_alt_1973 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), ))
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_use_dense_1976, G, frontier, level, level_idx, visited, ) = kernel_62000c5d94dc4c63981fa58f5404ba29(visited, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_use_dense_1976, G, frontier, level, level_idx, _visited_alt_1973, finch_size(visited, 0))
                    end
                end
            end
            _visited_in_dense_1975 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, _visited_use_dense_1976, G, frontier, level, level_idx, visited, ) = kernel_e46d6e2305f24cb4ad5fb6f25217795b(_visited_use_dense_1976, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, G, frontier, level, level_idx, visited, _visited_in_dense_1975)
            if _visited_use_dense_1976[]
                _visited_use_dense_1976 = glam_release!(_visited_use_dense_1976, glam_args)
                _frontier_stored_1960 = glam_dimension_size(_frontier_alt_1966, 0)
                _push_pull_cost_1963 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_1964 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_1965 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _push_pull_condition_1965, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_a5b31152d9f246d5937a19270949a403(_visited_alt_1973, _G_T_1959, _frontier_stored_1960, __G_T_1959_stored_1961, G, _G_stored_1962, __frontier_1951_alt_1985, _frontier_1951, _frontier_alt_1966, _visited_in_dense_1975, frontier, level, level_idx, visited, _push_pull_cost_1963, _push_pull_cost_1964, _push_pull_condition_1965)
                _frontier_stored_1960 = glam_release!(_frontier_stored_1960, glam_args)
                _push_pull_cost_1963 = glam_release!(_push_pull_cost_1963, glam_args)
                _push_pull_cost_1964 = glam_release!(_push_pull_cost_1964, glam_args)
                if _push_pull_condition_1965[]
                    _push_pull_condition_1965 = glam_release!(_push_pull_condition_1965, glam_args)
                    __G_T_1959_stored_1989 = glam_dimension_size(_G_T_1959, 1)
                    __frontier_1951_est_1990 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_1951_use_dense_1988 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_1988, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_c8555bb54b674c828d8d9efddcb7cab0(_visited_alt_1973, _G_T_1959, _frontier_alt_1966, __G_T_1959_stored_1989, __frontier_1951_alt_1985, __G_T_1959_stored_1961, _G_stored_1962, _frontier_1951, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_est_1990, __frontier_1951_use_dense_1988)
                    __G_T_1959_stored_1989 = glam_release!(__G_T_1959_stored_1989, glam_args)
                    __frontier_1951_est_1990 = glam_release!(__frontier_1951_est_1990, glam_args)
                    if __frontier_1951_use_dense_1988[]
                        __frontier_1951_alt_1985 = glam_release!(__frontier_1951_alt_1985, glam_args)
                        __frontier_1951_alt_1985 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_1959, 0), ))
                        _short_circuit_2657 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_1988, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_9371c325445640eb863cfd5fd10248b9(_frontier_alt_1966, _G_T_1959, _visited_alt_1973, __G_T_1959_stored_1961, __frontier_1951_use_dense_1988, _G_stored_1962, _frontier_1951, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_alt_1985, _short_circuit_2657, finch_size(_frontier_alt_1966, 0), finch_size(_G_T_1959, 0))
                        _short_circuit_2657 = glam_release!(_short_circuit_2657, glam_args)
                    else
                        _frontier_1951 = glam_release!(_frontier_1951, glam_args)
                        _frontier_1951 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_1959, 0), ))
                        _short_circuit_2701 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_ebc2e0dab0f645419d4a3a153ccc5e4c(_frontier_alt_1966, _G_T_1959, _visited_alt_1973, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_stored_1962, _visited_in_dense_1975, G, frontier, level, level_idx, visited, _frontier_1951, _short_circuit_2701, finch_size(_frontier_alt_1966, 0), finch_size(_G_T_1959, 0))
                        __frontier_1951_use_dense_1988 = glam_release!(__frontier_1951_use_dense_1988, glam_args)
                        _short_circuit_2701 = glam_release!(_short_circuit_2701, glam_args)
                        __frontier_1951_stored_1991 = glam_dimension_size(_frontier_1951, 0)
                        __frontier_1951_use_dense_1988 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_1988, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_be743ada92174b27931b6e0cdb68fd59(__frontier_1951_stored_1991, _frontier_1951, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_use_dense_1988)
                        __frontier_1951_stored_1991 = glam_release!(__frontier_1951_stored_1991, glam_args)
                        if __frontier_1951_use_dense_1988[]
                            __frontier_1951_alt_1985 = glam_release!(__frontier_1951_alt_1985, glam_args)
                            __frontier_1951_alt_1985 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1951, 0), ))
                            (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_1988, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_4a122df0aa6c46d1a7be98b49bedee1e(_frontier_1951, __G_T_1959_stored_1961, __frontier_1951_use_dense_1988, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_alt_1985, finch_size(_frontier_1951, 0))
                        end
                    end
                    __frontier_1951_in_dense_1987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_c5ce68bb0e304aeaad514d7a67166aaa(__frontier_1951_use_dense_1988, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_in_dense_1987)
                    __frontier_1951_use_dense_1988 = glam_release!(__frontier_1951_use_dense_1988, glam_args)
                else
                    _push_pull_condition_1965 = glam_release!(_push_pull_condition_1965, glam_args)
                    _G_stored_1993 = glam_dimension_size(G, 1)
                    __frontier_1951_est_1994 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_1951_use_dense_1992 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_1992, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_eadf69e796364f5dafe19782b7015bbd(_frontier_alt_1966, G, _visited_alt_1973, _G_stored_1993, __frontier_1951_alt_1985, __G_T_1959_stored_1961, _G_T_1959, _G_stored_1962, _frontier_1951, _visited_in_dense_1975, frontier, level, level_idx, visited, __frontier_1951_est_1994, __frontier_1951_use_dense_1992)
                    __frontier_1951_est_1994 = glam_release!(__frontier_1951_est_1994, glam_args)
                    _G_stored_1993 = glam_release!(_G_stored_1993, glam_args)
                    if __frontier_1951_use_dense_1992[]
                        __frontier_1951_alt_1985 = glam_release!(__frontier_1951_alt_1985, glam_args)
                        __frontier_1951_alt_1985 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_1992, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_818336eb739144af90369b56abe7a527(_frontier_alt_1966, G, _visited_alt_1973, __G_T_1959_stored_1961, __frontier_1951_use_dense_1992, _G_T_1959, _G_stored_1962, _frontier_1951, _visited_in_dense_1975, frontier, level, level_idx, visited, __frontier_1951_alt_1985, finch_size(_frontier_alt_1966, 0), finch_size(G, 1))
                    else
                        _frontier_1951 = glam_release!(_frontier_1951, glam_args)
                        _frontier_1951 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_fc6bcef11a98479f94ec4565a038d3a0(_frontier_alt_1966, G, _visited_alt_1973, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _visited_in_dense_1975, frontier, level, level_idx, visited, _frontier_1951, finch_size(_frontier_alt_1966, 0), finch_size(G, 1))
                        __frontier_1951_use_dense_1992 = glam_release!(__frontier_1951_use_dense_1992, glam_args)
                        __frontier_1951_stored_1995 = glam_dimension_size(_frontier_1951, 0)
                        __frontier_1951_use_dense_1992 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_1992, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_be743ada92174b27931b6e0cdb68fd59(__frontier_1951_stored_1995, _frontier_1951, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_use_dense_1992)
                        __frontier_1951_stored_1995 = glam_release!(__frontier_1951_stored_1995, glam_args)
                        if __frontier_1951_use_dense_1992[]
                            __frontier_1951_alt_1985 = glam_release!(__frontier_1951_alt_1985, glam_args)
                            __frontier_1951_alt_1985 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1951, 0), ))
                            (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_1992, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_4a122df0aa6c46d1a7be98b49bedee1e(_frontier_1951, __G_T_1959_stored_1961, __frontier_1951_use_dense_1992, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_alt_1985, finch_size(_frontier_1951, 0))
                        end
                    end
                    __frontier_1951_in_dense_1987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_c5ce68bb0e304aeaad514d7a67166aaa(__frontier_1951_use_dense_1992, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_in_dense_1987)
                    __frontier_1951_use_dense_1992 = glam_release!(__frontier_1951_use_dense_1992, glam_args)
                end
            else
                _visited_use_dense_1976 = glam_release!(_visited_use_dense_1976, glam_args)
                _visited_stored_2024 = glam_dimension_size(visited, 0)
                _frontier_stored_1960 = glam_dimension_size(_frontier_alt_1966, 0)
                _push_pull_cost_1963 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_1964 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_1965 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _push_pull_condition_1965, _visited_alt_1973, _visited_in_dense_1975, _visited_stored_2024, G, frontier, level, level_idx, visited, ) = kernel_96cce520e2124788a8d859cbf3a145af(visited, _visited_stored_2024, _G_T_1959, _frontier_stored_1960, __G_T_1959_stored_1961, G, _G_stored_1962, __frontier_1951_alt_1985, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, frontier, level, level_idx, _push_pull_cost_1963, _push_pull_cost_1964, _push_pull_condition_1965)
                _frontier_stored_1960 = glam_release!(_frontier_stored_1960, glam_args)
                _push_pull_cost_1963 = glam_release!(_push_pull_cost_1963, glam_args)
                _push_pull_cost_1964 = glam_release!(_push_pull_cost_1964, glam_args)
                if _push_pull_condition_1965[]
                    _push_pull_condition_1965 = glam_release!(_push_pull_condition_1965, glam_args)
                    __G_T_1959_stored_1997 = glam_dimension_size(_G_T_1959, 1)
                    __frontier_1951_est_1998 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_1951_use_dense_1996 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_1996, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_0818900641d443b1bd4d1156390a3aaa(visited, _visited_stored_2024, _G_T_1959, _frontier_alt_1966, __G_T_1959_stored_1997, __frontier_1951_alt_1985, __G_T_1959_stored_1961, _G_stored_1962, _frontier_1951, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, __frontier_1951_est_1998, __frontier_1951_use_dense_1996)
                    __G_T_1959_stored_1997 = glam_release!(__G_T_1959_stored_1997, glam_args)
                    __frontier_1951_est_1998 = glam_release!(__frontier_1951_est_1998, glam_args)
                    _visited_stored_2024 = glam_release!(_visited_stored_2024, glam_args)
                    if __frontier_1951_use_dense_1996[]
                        __frontier_1951_alt_1985 = glam_release!(__frontier_1951_alt_1985, glam_args)
                        __frontier_1951_alt_1985 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_1959, 0), ))
                        _short_circuit_3202 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_1996, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_76781746a56241959ac20a2988b13035(_frontier_alt_1966, _G_T_1959, visited, __G_T_1959_stored_1961, __frontier_1951_use_dense_1996, _G_stored_1962, _frontier_1951, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, __frontier_1951_alt_1985, _short_circuit_3202, finch_size(_frontier_alt_1966, 0), finch_size(_G_T_1959, 0))
                        _short_circuit_3202 = glam_release!(_short_circuit_3202, glam_args)
                    else
                        _frontier_1951 = glam_release!(_frontier_1951, glam_args)
                        _frontier_1951 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_1959, 0), ))
                        _short_circuit_3246 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_0802a8c1bd3443f2953126254ecc074e(_frontier_alt_1966, _G_T_1959, visited, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_stored_1962, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, _frontier_1951, _short_circuit_3246, finch_size(_frontier_alt_1966, 0), finch_size(_G_T_1959, 0))
                        __frontier_1951_use_dense_1996 = glam_release!(__frontier_1951_use_dense_1996, glam_args)
                        _short_circuit_3246 = glam_release!(_short_circuit_3246, glam_args)
                        __frontier_1951_stored_1999 = glam_dimension_size(_frontier_1951, 0)
                        __frontier_1951_use_dense_1996 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_1996, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_be743ada92174b27931b6e0cdb68fd59(__frontier_1951_stored_1999, _frontier_1951, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_use_dense_1996)
                        __frontier_1951_stored_1999 = glam_release!(__frontier_1951_stored_1999, glam_args)
                        if __frontier_1951_use_dense_1996[]
                            __frontier_1951_alt_1985 = glam_release!(__frontier_1951_alt_1985, glam_args)
                            __frontier_1951_alt_1985 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1951, 0), ))
                            (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_1996, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_4a122df0aa6c46d1a7be98b49bedee1e(_frontier_1951, __G_T_1959_stored_1961, __frontier_1951_use_dense_1996, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_alt_1985, finch_size(_frontier_1951, 0))
                        end
                    end
                    __frontier_1951_in_dense_1987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_c5ce68bb0e304aeaad514d7a67166aaa(__frontier_1951_use_dense_1996, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_in_dense_1987)
                    __frontier_1951_use_dense_1996 = glam_release!(__frontier_1951_use_dense_1996, glam_args)
                else
                    _push_pull_condition_1965 = glam_release!(_push_pull_condition_1965, glam_args)
                    _G_stored_2001 = glam_dimension_size(G, 1)
                    __frontier_1951_est_2002 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_1951_use_dense_2000 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2000, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_8d70adf1d85148e3a9addace7a2a7195(_frontier_alt_1966, G, visited, _visited_stored_2024, _G_stored_2001, __frontier_1951_alt_1985, __G_T_1959_stored_1961, _G_T_1959, _G_stored_1962, _frontier_1951, _visited_alt_1973, _visited_in_dense_1975, frontier, level, level_idx, __frontier_1951_est_2002, __frontier_1951_use_dense_2000)
                    __frontier_1951_est_2002 = glam_release!(__frontier_1951_est_2002, glam_args)
                    _G_stored_2001 = glam_release!(_G_stored_2001, glam_args)
                    _visited_stored_2024 = glam_release!(_visited_stored_2024, glam_args)
                    if __frontier_1951_use_dense_2000[]
                        __frontier_1951_alt_1985 = glam_release!(__frontier_1951_alt_1985, glam_args)
                        __frontier_1951_alt_1985 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2000, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_430c9970450c41f4b29eb986fac6a1d6(_frontier_alt_1966, G, visited, __G_T_1959_stored_1961, __frontier_1951_use_dense_2000, _G_T_1959, _G_stored_1962, _frontier_1951, _visited_alt_1973, _visited_in_dense_1975, frontier, level, level_idx, __frontier_1951_alt_1985, finch_size(_frontier_alt_1966, 0), finch_size(G, 1))
                    else
                        _frontier_1951 = glam_release!(_frontier_1951, glam_args)
                        _frontier_1951 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_1de39fa42c364d8e81d3b1c02b7ebec7(_frontier_alt_1966, G, visited, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _visited_alt_1973, _visited_in_dense_1975, frontier, level, level_idx, _frontier_1951, finch_size(_frontier_alt_1966, 0), finch_size(G, 1))
                        __frontier_1951_use_dense_2000 = glam_release!(__frontier_1951_use_dense_2000, glam_args)
                        __frontier_1951_stored_2003 = glam_dimension_size(_frontier_1951, 0)
                        __frontier_1951_use_dense_2000 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2000, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_be743ada92174b27931b6e0cdb68fd59(__frontier_1951_stored_2003, _frontier_1951, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_use_dense_2000)
                        __frontier_1951_stored_2003 = glam_release!(__frontier_1951_stored_2003, glam_args)
                        if __frontier_1951_use_dense_2000[]
                            __frontier_1951_alt_1985 = glam_release!(__frontier_1951_alt_1985, glam_args)
                            __frontier_1951_alt_1985 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1951, 0), ))
                            (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2000, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_4a122df0aa6c46d1a7be98b49bedee1e(_frontier_1951, __G_T_1959_stored_1961, __frontier_1951_use_dense_2000, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_alt_1985, finch_size(_frontier_1951, 0))
                        end
                    end
                    __frontier_1951_in_dense_1987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_c5ce68bb0e304aeaad514d7a67166aaa(__frontier_1951_use_dense_2000, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_in_dense_1987)
                    __frontier_1951_use_dense_2000 = glam_release!(__frontier_1951_use_dense_2000, glam_args)
                end
            end
        else
            _frontier_in_dense_1968 = glam_release!(_frontier_in_dense_1968, glam_args)
            (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_d48b7b0c500d4649a471e0dcb4048aec(level, frontier, level_idx, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, visited, finch_size(frontier, 0))
            if _visited_in_dense_1975[]
                _visited_in_dense_1975 = glam_release!(_visited_in_dense_1975, glam_args)
                _visited_use_dense_1980 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_use_dense_1980, G, frontier, level, level_idx, visited, ) = kernel_7b94d8c8c17649f8a300a3b1f22676f2(_visited_alt_1973, frontier, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, G, level, level_idx, visited, _visited_use_dense_1980, finch_size(frontier, 0))
            else
                _visited_in_dense_1975 = glam_release!(_visited_in_dense_1975, glam_args)
                _frontier_stored_1981 = glam_dimension_size(frontier, 0)
                _visited_stored_1982 = glam_dimension_size(visited, 0)
                _visited_est_1983 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _visited_use_dense_1980 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_use_dense_1980, G, frontier, level, level_idx, visited, ) = kernel_077923737aa4419faafcb4851d927187(_visited_stored_1982, _frontier_stored_1981, _visited_alt_1973, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, G, frontier, level, level_idx, visited, _visited_est_1983, _visited_use_dense_1980)
                _frontier_stored_1981 = glam_release!(_frontier_stored_1981, glam_args)
                _visited_est_1983 = glam_release!(_visited_est_1983, glam_args)
                _visited_stored_1982 = glam_release!(_visited_stored_1982, glam_args)
                if _visited_use_dense_1980[]
                    _visited_alt_1973 = glam_release!(_visited_alt_1973, glam_args)
                    _visited_alt_1973 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), ))
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_use_dense_1980, G, frontier, level, level_idx, visited, ) = kernel_7da0ecb2d0a44070ae47e5ae88f1e949(visited, frontier, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_use_dense_1980, G, level, level_idx, _visited_alt_1973, finch_size(visited, 0))
                else
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, G, frontier, level, level_idx, visited, ) = kernel_c93234905b554b269433b11c4d11a326(visited, frontier, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, G, level, level_idx, finch_size(frontier, 0))
                    _visited_use_dense_1980 = glam_release!(_visited_use_dense_1980, glam_args)
                    _visited_stored_1984 = glam_dimension_size(visited, 0)
                    _visited_use_dense_1980 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_use_dense_1980, G, frontier, level, level_idx, visited, ) = kernel_2783ed144323445eb1d3bcf6be0df0e0(_visited_stored_1984, visited, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, G, frontier, level, level_idx, _visited_use_dense_1980)
                    _visited_stored_1984 = glam_release!(_visited_stored_1984, glam_args)
                    if _visited_use_dense_1980[]
                        _visited_alt_1973 = glam_release!(_visited_alt_1973, glam_args)
                        _visited_alt_1973 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), ))
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_use_dense_1980, G, frontier, level, level_idx, visited, ) = kernel_62000c5d94dc4c63981fa58f5404ba29(visited, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_use_dense_1980, G, frontier, level, level_idx, _visited_alt_1973, finch_size(visited, 0))
                    end
                end
            end
            _visited_in_dense_1975 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, _visited_use_dense_1980, G, frontier, level, level_idx, visited, ) = kernel_e46d6e2305f24cb4ad5fb6f25217795b(_visited_use_dense_1980, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, G, frontier, level, level_idx, visited, _visited_in_dense_1975)
            if _visited_use_dense_1980[]
                _visited_use_dense_1980 = glam_release!(_visited_use_dense_1980, glam_args)
                _frontier_stored_1960 = glam_dimension_size(frontier, 0)
                _push_pull_cost_1963 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_1964 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_1965 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _push_pull_condition_1965, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_a5b31152d9f246d5937a19270949a403(_visited_alt_1973, _G_T_1959, _frontier_stored_1960, __G_T_1959_stored_1961, G, _G_stored_1962, __frontier_1951_alt_1985, _frontier_1951, _frontier_alt_1966, _visited_in_dense_1975, frontier, level, level_idx, visited, _push_pull_cost_1963, _push_pull_cost_1964, _push_pull_condition_1965)
                _frontier_stored_1960 = glam_release!(_frontier_stored_1960, glam_args)
                _push_pull_cost_1963 = glam_release!(_push_pull_cost_1963, glam_args)
                _push_pull_cost_1964 = glam_release!(_push_pull_cost_1964, glam_args)
                if _push_pull_condition_1965[]
                    _push_pull_condition_1965 = glam_release!(_push_pull_condition_1965, glam_args)
                    _frontier_stored_2005 = glam_dimension_size(frontier, 0)
                    __G_T_1959_stored_2006 = glam_dimension_size(_G_T_1959, 1)
                    __frontier_1951_est_2007 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_1951_use_dense_2004 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2004, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_d71ddb29e89c47ab8afdcab6d70e867f(_visited_alt_1973, _G_T_1959, _frontier_stored_2005, __G_T_1959_stored_2006, __frontier_1951_alt_1985, __G_T_1959_stored_1961, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_est_2007, __frontier_1951_use_dense_2004)
                    __G_T_1959_stored_2006 = glam_release!(__G_T_1959_stored_2006, glam_args)
                    __frontier_1951_est_2007 = glam_release!(__frontier_1951_est_2007, glam_args)
                    _frontier_stored_2005 = glam_release!(_frontier_stored_2005, glam_args)
                    if __frontier_1951_use_dense_2004[]
                        __frontier_1951_alt_1985 = glam_release!(__frontier_1951_alt_1985, glam_args)
                        __frontier_1951_alt_1985 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_1959, 0), ))
                        _short_circuit_4018 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2004, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_47316f65f11a45779af11b17f008c416(frontier, _G_T_1959, _visited_alt_1973, __G_T_1959_stored_1961, __frontier_1951_use_dense_2004, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_in_dense_1975, G, level, level_idx, visited, __frontier_1951_alt_1985, _short_circuit_4018, finch_size(frontier, 0), finch_size(_G_T_1959, 0))
                        _short_circuit_4018 = glam_release!(_short_circuit_4018, glam_args)
                    else
                        _frontier_1951 = glam_release!(_frontier_1951, glam_args)
                        _frontier_1951 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_1959, 0), ))
                        _short_circuit_4062 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_2361149762ed40a6bce28b5e4faa9d38(frontier, _G_T_1959, _visited_alt_1973, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_stored_1962, _frontier_alt_1966, _visited_in_dense_1975, G, level, level_idx, visited, _frontier_1951, _short_circuit_4062, finch_size(frontier, 0), finch_size(_G_T_1959, 0))
                        __frontier_1951_use_dense_2004 = glam_release!(__frontier_1951_use_dense_2004, glam_args)
                        _short_circuit_4062 = glam_release!(_short_circuit_4062, glam_args)
                        __frontier_1951_stored_2008 = glam_dimension_size(_frontier_1951, 0)
                        __frontier_1951_use_dense_2004 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2004, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_be743ada92174b27931b6e0cdb68fd59(__frontier_1951_stored_2008, _frontier_1951, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_use_dense_2004)
                        __frontier_1951_stored_2008 = glam_release!(__frontier_1951_stored_2008, glam_args)
                        if __frontier_1951_use_dense_2004[]
                            __frontier_1951_alt_1985 = glam_release!(__frontier_1951_alt_1985, glam_args)
                            __frontier_1951_alt_1985 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1951, 0), ))
                            (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2004, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_4a122df0aa6c46d1a7be98b49bedee1e(_frontier_1951, __G_T_1959_stored_1961, __frontier_1951_use_dense_2004, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_alt_1985, finch_size(_frontier_1951, 0))
                        end
                    end
                    __frontier_1951_in_dense_1987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_c5ce68bb0e304aeaad514d7a67166aaa(__frontier_1951_use_dense_2004, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_in_dense_1987)
                    __frontier_1951_use_dense_2004 = glam_release!(__frontier_1951_use_dense_2004, glam_args)
                else
                    _push_pull_condition_1965 = glam_release!(_push_pull_condition_1965, glam_args)
                    _frontier_stored_2010 = glam_dimension_size(frontier, 0)
                    _G_stored_2011 = glam_dimension_size(G, 1)
                    __frontier_1951_est_2012 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_1951_use_dense_2009 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2009, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_0962ab97bffa4e42a7d60e751c96cd2c(_frontier_stored_2010, G, _visited_alt_1973, _G_stored_2011, __frontier_1951_alt_1985, __G_T_1959_stored_1961, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_in_dense_1975, frontier, level, level_idx, visited, __frontier_1951_est_2012, __frontier_1951_use_dense_2009)
                    __frontier_1951_est_2012 = glam_release!(__frontier_1951_est_2012, glam_args)
                    _G_stored_2011 = glam_release!(_G_stored_2011, glam_args)
                    _frontier_stored_2010 = glam_release!(_frontier_stored_2010, glam_args)
                    if __frontier_1951_use_dense_2009[]
                        __frontier_1951_alt_1985 = glam_release!(__frontier_1951_alt_1985, glam_args)
                        __frontier_1951_alt_1985 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2009, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_87f49459359f4609a5f2620443aaa4c3(frontier, G, _visited_alt_1973, __G_T_1959_stored_1961, __frontier_1951_use_dense_2009, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_in_dense_1975, level, level_idx, visited, __frontier_1951_alt_1985, finch_size(frontier, 0), finch_size(G, 1))
                    else
                        _frontier_1951 = glam_release!(_frontier_1951, glam_args)
                        _frontier_1951 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_346f738eaf2f400c964b09ff7d8d3d37(frontier, G, _visited_alt_1973, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_in_dense_1975, level, level_idx, visited, _frontier_1951, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_1951_use_dense_2009 = glam_release!(__frontier_1951_use_dense_2009, glam_args)
                        __frontier_1951_stored_2013 = glam_dimension_size(_frontier_1951, 0)
                        __frontier_1951_use_dense_2009 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2009, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_be743ada92174b27931b6e0cdb68fd59(__frontier_1951_stored_2013, _frontier_1951, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_use_dense_2009)
                        __frontier_1951_stored_2013 = glam_release!(__frontier_1951_stored_2013, glam_args)
                        if __frontier_1951_use_dense_2009[]
                            __frontier_1951_alt_1985 = glam_release!(__frontier_1951_alt_1985, glam_args)
                            __frontier_1951_alt_1985 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1951, 0), ))
                            (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2009, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_4a122df0aa6c46d1a7be98b49bedee1e(_frontier_1951, __G_T_1959_stored_1961, __frontier_1951_use_dense_2009, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_alt_1985, finch_size(_frontier_1951, 0))
                        end
                    end
                    __frontier_1951_in_dense_1987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_c5ce68bb0e304aeaad514d7a67166aaa(__frontier_1951_use_dense_2009, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_in_dense_1987)
                    __frontier_1951_use_dense_2009 = glam_release!(__frontier_1951_use_dense_2009, glam_args)
                end
            else
                _visited_use_dense_1980 = glam_release!(_visited_use_dense_1980, glam_args)
                _visited_stored_2025 = glam_dimension_size(visited, 0)
                _frontier_stored_1960 = glam_dimension_size(frontier, 0)
                _push_pull_cost_1963 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_1964 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_1965 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _push_pull_condition_1965, _visited_alt_1973, _visited_in_dense_1975, _visited_stored_2025, G, frontier, level, level_idx, visited, ) = kernel_96cce520e2124788a8d859cbf3a145af(visited, _visited_stored_2025, _G_T_1959, _frontier_stored_1960, __G_T_1959_stored_1961, G, _G_stored_1962, __frontier_1951_alt_1985, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, frontier, level, level_idx, _push_pull_cost_1963, _push_pull_cost_1964, _push_pull_condition_1965)
                _frontier_stored_1960 = glam_release!(_frontier_stored_1960, glam_args)
                _push_pull_cost_1963 = glam_release!(_push_pull_cost_1963, glam_args)
                _push_pull_cost_1964 = glam_release!(_push_pull_cost_1964, glam_args)
                if _push_pull_condition_1965[]
                    _push_pull_condition_1965 = glam_release!(_push_pull_condition_1965, glam_args)
                    _frontier_stored_2015 = glam_dimension_size(frontier, 0)
                    __G_T_1959_stored_2016 = glam_dimension_size(_G_T_1959, 1)
                    __frontier_1951_est_2017 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_1951_use_dense_2014 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2014, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_5c10e26540cd483685f04f031e0490e5(visited, _visited_stored_2025, _G_T_1959, _frontier_stored_2015, __G_T_1959_stored_2016, __frontier_1951_alt_1985, __G_T_1959_stored_1961, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, __frontier_1951_est_2017, __frontier_1951_use_dense_2014)
                    __G_T_1959_stored_2016 = glam_release!(__G_T_1959_stored_2016, glam_args)
                    __frontier_1951_est_2017 = glam_release!(__frontier_1951_est_2017, glam_args)
                    _frontier_stored_2015 = glam_release!(_frontier_stored_2015, glam_args)
                    _visited_stored_2025 = glam_release!(_visited_stored_2025, glam_args)
                    if __frontier_1951_use_dense_2014[]
                        __frontier_1951_alt_1985 = glam_release!(__frontier_1951_alt_1985, glam_args)
                        __frontier_1951_alt_1985 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_1959, 0), ))
                        _short_circuit_4567 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2014, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_50e8db0523fa4a4ea1e041c370e802ad(frontier, _G_T_1959, visited, __G_T_1959_stored_1961, __frontier_1951_use_dense_2014, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, level, level_idx, __frontier_1951_alt_1985, _short_circuit_4567, finch_size(frontier, 0), finch_size(_G_T_1959, 0))
                        _short_circuit_4567 = glam_release!(_short_circuit_4567, glam_args)
                    else
                        _frontier_1951 = glam_release!(_frontier_1951, glam_args)
                        _frontier_1951 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_1959, 0), ))
                        _short_circuit_4611 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_e6b673a5ca274c35aacfe28fc4033e55(frontier, _G_T_1959, visited, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, level, level_idx, _frontier_1951, _short_circuit_4611, finch_size(frontier, 0), finch_size(_G_T_1959, 0))
                        __frontier_1951_use_dense_2014 = glam_release!(__frontier_1951_use_dense_2014, glam_args)
                        _short_circuit_4611 = glam_release!(_short_circuit_4611, glam_args)
                        __frontier_1951_stored_2018 = glam_dimension_size(_frontier_1951, 0)
                        __frontier_1951_use_dense_2014 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2014, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_be743ada92174b27931b6e0cdb68fd59(__frontier_1951_stored_2018, _frontier_1951, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_use_dense_2014)
                        __frontier_1951_stored_2018 = glam_release!(__frontier_1951_stored_2018, glam_args)
                        if __frontier_1951_use_dense_2014[]
                            __frontier_1951_alt_1985 = glam_release!(__frontier_1951_alt_1985, glam_args)
                            __frontier_1951_alt_1985 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1951, 0), ))
                            (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2014, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_4a122df0aa6c46d1a7be98b49bedee1e(_frontier_1951, __G_T_1959_stored_1961, __frontier_1951_use_dense_2014, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_alt_1985, finch_size(_frontier_1951, 0))
                        end
                    end
                    __frontier_1951_in_dense_1987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_c5ce68bb0e304aeaad514d7a67166aaa(__frontier_1951_use_dense_2014, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_in_dense_1987)
                    __frontier_1951_use_dense_2014 = glam_release!(__frontier_1951_use_dense_2014, glam_args)
                else
                    _push_pull_condition_1965 = glam_release!(_push_pull_condition_1965, glam_args)
                    _frontier_stored_2020 = glam_dimension_size(frontier, 0)
                    _G_stored_2021 = glam_dimension_size(G, 1)
                    __frontier_1951_est_2022 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_1951_use_dense_2019 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2019, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_1168956aaec14189aaf418212e082778(_frontier_stored_2020, G, visited, _visited_stored_2025, _G_stored_2021, __frontier_1951_alt_1985, __G_T_1959_stored_1961, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, frontier, level, level_idx, __frontier_1951_est_2022, __frontier_1951_use_dense_2019)
                    __frontier_1951_est_2022 = glam_release!(__frontier_1951_est_2022, glam_args)
                    _G_stored_2021 = glam_release!(_G_stored_2021, glam_args)
                    _frontier_stored_2020 = glam_release!(_frontier_stored_2020, glam_args)
                    _visited_stored_2025 = glam_release!(_visited_stored_2025, glam_args)
                    if __frontier_1951_use_dense_2019[]
                        __frontier_1951_alt_1985 = glam_release!(__frontier_1951_alt_1985, glam_args)
                        __frontier_1951_alt_1985 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2019, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_5e956972d0f54c78846bf5a6baf20497(frontier, G, visited, __G_T_1959_stored_1961, __frontier_1951_use_dense_2019, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, level, level_idx, __frontier_1951_alt_1985, finch_size(frontier, 0), finch_size(G, 1))
                    else
                        _frontier_1951 = glam_release!(_frontier_1951, glam_args)
                        _frontier_1951 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_7de56813dddb4b70a54d418dbfe27e3c(frontier, G, visited, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, level, level_idx, _frontier_1951, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_1951_use_dense_2019 = glam_release!(__frontier_1951_use_dense_2019, glam_args)
                        __frontier_1951_stored_2023 = glam_dimension_size(_frontier_1951, 0)
                        __frontier_1951_use_dense_2019 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2019, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_be743ada92174b27931b6e0cdb68fd59(__frontier_1951_stored_2023, _frontier_1951, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_use_dense_2019)
                        __frontier_1951_stored_2023 = glam_release!(__frontier_1951_stored_2023, glam_args)
                        if __frontier_1951_use_dense_2019[]
                            __frontier_1951_alt_1985 = glam_release!(__frontier_1951_alt_1985, glam_args)
                            __frontier_1951_alt_1985 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1951, 0), ))
                            (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_use_dense_2019, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_4a122df0aa6c46d1a7be98b49bedee1e(_frontier_1951, __G_T_1959_stored_1961, __frontier_1951_use_dense_2019, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_alt_1985, finch_size(_frontier_1951, 0))
                        end
                    end
                    __frontier_1951_in_dense_1987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_c5ce68bb0e304aeaad514d7a67166aaa(__frontier_1951_use_dense_2019, __G_T_1959_stored_1961, __frontier_1951_alt_1985, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, __frontier_1951_in_dense_1987)
                    __frontier_1951_use_dense_2019 = glam_release!(__frontier_1951_use_dense_2019, glam_args)
                end
            end
        end
        if __frontier_1951_in_dense_1987[]
            __frontier_1951_stored_1970 = glam_dimension_size(__frontier_1951_alt_1985, 0)
            _frontier_est_1971 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_1969 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _frontier_use_dense_1969, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_aeae13e0bf474189ab6e8dc3d554bb6d(__frontier_1951_stored_1970, _frontier_alt_1966, __G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, _frontier_est_1971, _frontier_use_dense_1969)
            __frontier_1951_stored_1970 = glam_release!(__frontier_1951_stored_1970, glam_args)
            _frontier_est_1971 = glam_release!(_frontier_est_1971, glam_args)
            if _frontier_use_dense_1969[]
                _frontier_alt_1966 = glam_release!(_frontier_alt_1966, glam_args)
                _frontier_alt_1966 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_1951_alt_1985, 0), ))
                (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _frontier_use_dense_1969, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_a1cfe65c42824e328e08e11d9da1dbd5(__frontier_1951_alt_1985, __G_T_1959_stored_1961, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_use_dense_1969, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, _frontier_alt_1966, finch_size(__frontier_1951_alt_1985, 0))
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_1951_alt_1985, 0), ))
                (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_65d72ca281514944935661052e166975(__frontier_1951_alt_1985, __G_T_1959_stored_1961, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, level, level_idx, visited, frontier, finch_size(__frontier_1951_alt_1985, 0))
                _frontier_use_dense_1969 = glam_release!(_frontier_use_dense_1969, glam_args)
                _frontier_stored_1972 = glam_dimension_size(frontier, 0)
                _frontier_use_dense_1969 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _frontier_use_dense_1969, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_2ec4048aa5f642788a4ff8d303a05af5(_frontier_stored_1972, frontier, __G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, level, level_idx, visited, _frontier_use_dense_1969)
                _frontier_stored_1972 = glam_release!(_frontier_stored_1972, glam_args)
                if _frontier_use_dense_1969[]
                    _frontier_alt_1966 = glam_release!(_frontier_alt_1966, glam_args)
                    _frontier_alt_1966 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), ))
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _frontier_use_dense_1969, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_21da3800123c481ba0bdfdd5d35e71fa(frontier, __G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_use_dense_1969, _visited_alt_1973, _visited_in_dense_1975, G, level, level_idx, visited, _frontier_alt_1966, finch_size(frontier, 0))
                end
            end
        else
            __frontier_1951_stored_1970 = glam_dimension_size(_frontier_1951, 0)
            _frontier_est_1971 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_1969 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _frontier_use_dense_1969, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_aeae13e0bf474189ab6e8dc3d554bb6d(__frontier_1951_stored_1970, _frontier_alt_1966, __G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, _frontier_est_1971, _frontier_use_dense_1969)
            __frontier_1951_stored_1970 = glam_release!(__frontier_1951_stored_1970, glam_args)
            _frontier_est_1971 = glam_release!(_frontier_est_1971, glam_args)
            if _frontier_use_dense_1969[]
                _frontier_alt_1966 = glam_release!(_frontier_alt_1966, glam_args)
                _frontier_alt_1966 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1951, 0), ))
                (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _frontier_use_dense_1969, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_a83763b6c24340d18d48361cb7e67cb5(_frontier_1951, __G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_use_dense_1969, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, _frontier_alt_1966, finch_size(_frontier_1951, 0))
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_1951, 0), ))
                (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_65194c908b384539beb32b15f03fc93e(_frontier_1951, __G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, level, level_idx, visited, frontier, finch_size(_frontier_1951, 0))
                _frontier_use_dense_1969 = glam_release!(_frontier_use_dense_1969, glam_args)
                _frontier_stored_1972 = glam_dimension_size(frontier, 0)
                _frontier_use_dense_1969 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _frontier_use_dense_1969, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_2ec4048aa5f642788a4ff8d303a05af5(_frontier_stored_1972, frontier, __G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, level, level_idx, visited, _frontier_use_dense_1969)
                _frontier_stored_1972 = glam_release!(_frontier_stored_1972, glam_args)
                if _frontier_use_dense_1969[]
                    _frontier_alt_1966 = glam_release!(_frontier_alt_1966, glam_args)
                    _frontier_alt_1966 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1951, 0), ))
                    (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _frontier_use_dense_1969, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_a83763b6c24340d18d48361cb7e67cb5(_frontier_1951, __G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_use_dense_1969, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, _frontier_alt_1966, finch_size(_frontier_1951, 0))
                end
            end
        end
        _frontier_in_dense_1968 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _frontier_in_dense_1968, _frontier_use_dense_1969, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, ) = kernel_a635a374272f4fa0a1c1d478f6ba6d53(_frontier_use_dense_1969, level_idx, __G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, visited, _frontier_in_dense_1968)
        if _frontier_use_dense_1969[]
            _frontier_use_dense_1969 = glam_release!(_frontier_use_dense_1969, glam_args)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _frontier_in_dense_1968, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, nonempty, visited, ) = kernel_06390756b94346bb8354d5bb25f7e5ea(_frontier_alt_1966, __G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_in_dense_1968, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, visited, nonempty, finch_size(_frontier_alt_1966, 0))
        else
            _frontier_use_dense_1969 = glam_release!(_frontier_use_dense_1969, glam_args)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _frontier_in_dense_1968, _visited_alt_1973, _visited_in_dense_1975, G, frontier, level, level_idx, nonempty, visited, ) = kernel_03a886701c6f48a0a0366f30e4a34afa(frontier, __G_T_1959_stored_1961, __frontier_1951_alt_1985, __frontier_1951_in_dense_1987, _G_T_1959, _G_stored_1962, _frontier_1951, _frontier_alt_1966, _frontier_in_dense_1968, _visited_alt_1973, _visited_in_dense_1975, G, level, level_idx, visited, nonempty, finch_size(frontier, 0))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    __G_T_1959_stored_1961 = glam_release!(__G_T_1959_stored_1961, glam_args)
    __frontier_1951_alt_1985 = glam_release!(__frontier_1951_alt_1985, glam_args)
    _G_T_1959 = glam_release!(_G_T_1959, glam_args)
    _G_stored_1962 = glam_release!(_G_stored_1962, glam_args)
    _frontier_1951 = glam_release!(_frontier_1951, glam_args)
    _frontier_alt_1966 = glam_release!(_frontier_alt_1966, glam_args)
    _visited_alt_1973 = glam_release!(_visited_alt_1973, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    visited = glam_release!(visited, glam_args)
    if _frontier_in_dense_1968[]
        _frontier_in_dense_1968 = glam_release!(_frontier_in_dense_1968, glam_args)
    else
        _frontier_in_dense_1968 = glam_release!(_frontier_in_dense_1968, glam_args)
    end
    if _visited_in_dense_1975[]
        _visited_in_dense_1975 = glam_release!(_visited_in_dense_1975, glam_args)
    else
        _visited_in_dense_1975 = glam_release!(_visited_in_dense_1975, glam_args)
    end
    if __frontier_1951_in_dense_1987[]
        __frontier_1951_in_dense_1987 = glam_release!(__frontier_1951_in_dense_1987, glam_args)
    else
        __frontier_1951_in_dense_1987 = glam_release!(__frontier_1951_in_dense_1987, glam_args)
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
