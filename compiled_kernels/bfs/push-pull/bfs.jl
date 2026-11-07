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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1951 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1951, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_4630208918b4465ba925cddd381111ed(v0,v1,v2)
        v2[] := finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#1952 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1952, G, frontier
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_1e6d5a6f1325427bb254616f5ac8f879(v0,v1,v2,v3)
        v0[identity(v1[] + 1)] := true
        v3[] := finch_size(v2,0)
        return v3,v2,v0
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #init_arg#1953 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1953, G, frontier, level
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_53959f3a5d8c4fffb47833bd87e02272(v0,v1,v2,v3)
        v3[] := finch_size(v0,0)
        return v3,v0,v1,v2
    end
end)

# block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#1954 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1954, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_12c087911a0843afaa613bae25a7af97(v0,v1,v2,v3,v4,v5,v6)
        v4[] := 1
        v5[] := true
        v6[] := finch_size(v0,0)
        return v6,v1,v0,v2,v4,v5,v3
    end
end)

# block kernel 4
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #init_arg#1957 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#1950, #init_arg#1957, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_00dd17b6bb744fdfb41cc1c3d7629554(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := finch_size(v0,0)
        return v1,v7,v2,v0,v3,v4,v5,v6
    end
end)

# block kernel 5
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#1964 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #init_arg#1964, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_dae2e6400c5f4e77be33d345fde04aae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := false
        v9[] := finch_size(v0,0)
        return v1,v2,v8,v9,v3,v4,v5,v6,v7,v0
    end
end)

# block kernel 6
# arguments: #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#1971 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#1956, #frontier_in_dense#1958, #init_arg#1971, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_871a9beb26c14fe5a98bbc9f4a5c2951(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := false
        v11[] := finch_size(v0,0)
        return v1,v2,v11,v3,v10,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 7
# arguments: ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0a93369440da4dcab2c6054caed90d0f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := false
        return v0,v11,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 8
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v17 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_c48d2659eeaf4fe8844041028c1f9043(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v21)
        for v22 = 1:v14
            v0[v22] |= (v1[v22] * v2[])
        end
        for v23 = 1:v14
            if !isequal(v1[v23],false)
                v3[v23] |= v1[v23]
            end
        end
        v11 .= false
        for v24 = 1:v14
            if !isequal(v1[v24],false)
                for v25 = 1:v17
                    if !isequal(Finch.and(Finch.and(v1[v24],v4[v25,v24]),!(v3[Finch.follow(v25)])),false)
                        v11[v25] |= Finch.and(Finch.and(v1[v24],v4[v25,v24]),!(v3[Finch.follow(v25)]))
                    end
                end
            end
        end
        v1 .= false
        for v26 = 1:v21
            if !isequal(v11[v26],false)
                v1[v26] <<Finch.initwrite(false)>>= v11[v26]
            end
        end
        v2[] += 1
        v12 .= false
        for v27 = 1:v21
            v12[] |= v11[v27]
        end
        return v5,v6,v11,v7,v8,v9,v10,v4,v1,v0,v2,v12,v3
    end
end)

# block kernel 9
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = 1
    Finch.@finch_kernel function kernel_d6114217ba29440c888c58349d7a8cee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        for v33 = 1:v23
            v0[v33] |= (v1[v33] * v2[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v16,v17,v18,v19,v20,v0,v2,v21
    end
end)

# block kernel 10
# arguments: #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_use_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_use_dense#1966, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
    Finch.@finch_kernel function kernel_d8a694570de241789922602678ef9cd3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        for v33 = 1:v23
            v0[v33] |= v1[v33]
        end
        v21[] := true
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v0,v21,v16,v17,v18,v19,v20
    end
end)

# block kernel 11
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = 1
    Finch.@finch_kernel function kernel_a9fca4474b2e4e7283d631b174807bd6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        for v32 = 1:v22
            if !isequal(v1[v32],false)
                v0[v32] |= v1[v32]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18,v19,v20,v0
    end
end)

# block kernel 12
# arguments: #visited_stored#1967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_use_dense#1966, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2f1d78f31ea04d68a4a7b1f471a7e3fd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v22,v18,v19,v20,v21,v1
    end
end)

# block kernel 13
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_use_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_use_dense#1966, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = 1
    Finch.@finch_kernel function kernel_ed172ba7610d4437993c35bdc8fc5735(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            v21[v33] <<Finch.initwrite(false)>>= v0[v33]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v16,v17,v18,v19,v20,v0
    end
end)

# block kernel 14
# arguments: #visited_use_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, #visited_use_dense#1966, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2d765b9ff93147f997ef6535c270b8f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22,v0,v17,v18,v19,v20,v21
    end
end)

# block kernel 15
# arguments: #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2008 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2010 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #push_pull_condition#2010, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7aab05f315974a5a916d22bbec5e3020(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1))
        v21[] := (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(finch_size(v0,0),v5[]),1))
        v22[] := (v20[] <= v21[])
        return v3,v6,v7,v8,v9,v10,v11,v12,v1,v5,v13,v2,v14,v22,v0,v15,v4,v16,v17,v18,v19
    end
end)

# block kernel 16
# arguments: #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#2826 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_155b0b3e61d74a609f0a02f97edd2726(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= false
        for v33 = 1:v23
            if isequal(v2[v33],false)
                v21 .= false
                for v34 = 1:v22
                    v21[] |= Finch.and(Finch.and(v0[v34],v1[v34,v33]),!(v2[v33]))
                end
                v20[v33] |= v21[]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v1,v11,v12,v0,v13,v2,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 17
# arguments: #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_2401e3a028a347adb0ba2410f057fad6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                for v33 = 1:v23
                    v20[v33] |= Finch.and(Finch.and(v0[v32],v1[v33,v32]),!(v2[v33]))
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v11,v12,v13,v0,v14,v2,v15,v1,v16,v17,v18,v19
    end
end)

# block kernel 18
# arguments: ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_nnz#1975 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1950_use_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#1950_to_sparse#1974 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_to_sparse#1974, ##frontier#1950_use_dense#1973, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
    Finch.@finch_kernel function kernel_47a97263b78e46da990dc2feca0e604a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v21 .= 0
        for v35 = 1:v24
            v21[] += !isequal(v0[v35],false)
        end
        v22[] := (v21[] > (0.1 * finch_size(v0,0)))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v23,v22,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 19
# arguments: ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_use_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_use_dense#1973, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
    Finch.@finch_kernel function kernel_05baa17cf85941569e9d2eb8cd55790b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            if !isequal(v0[v33],false)
                v21[v33] <<Finch.initwrite(false)>>= v0[v33]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v21,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 20
# arguments: #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2016 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier_alt#1956, #frontier_in_dense#1958, #push_pull_condition#2016, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_99b275aaa0cd4e17a14c37b396ca59e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1))
        v21[] := (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(finch_size(v0,0),v5[]),1))
        v22[] := (v20[] <= v21[])
        return v6,v3,v7,v8,v9,v10,v11,v12,v13,v1,v5,v2,v14,v22,v0,v15,v4,v16,v17,v18,v19
    end
end)

# block kernel 21
# arguments: #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#3055 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_83a0d4fb85274f1d8412fc94f0eb401e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= false
        for v33 = 1:v23
            if isequal(v2[v33],false)
                v21 .= false
                for v34 = 1:v22
                    v21[] |= Finch.and(Finch.and(v0[v34],v1[v34,v33]),!(v2[v33]))
                end
                if !isequal(v21[],false)
                    v20[v33] |= v21[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v20,v0,v13,v2,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 22
# arguments: #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_f8998519068d4f66970142afaeaf0c25(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                for v33 = 1:v23
                    if !isequal(Finch.and(Finch.and(v0[v32],v1[v33,v32]),!(v2[v33])),false)
                        v20[v33] |= Finch.and(Finch.and(v0[v32],v1[v33,v32]),!(v2[v33]))
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v20,v0,v14,v2,v15,v1,v16,v17,v18,v19
    end
end)

# block kernel 23
# arguments: ##frontier#1950_stored#1976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_use_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_use_dense#1973, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_58721e6a6dbb4598a8848166bd1cb314(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v22,v11,v12,v1,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 24
# arguments: #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_use_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_use_dense#1973, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = 1
    Finch.@finch_kernel function kernel_ae2ad425f4194628bc81f4b58f2e3143(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            v21[v33] <<Finch.initwrite(false)>>= v0[v33]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v21,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 25
# arguments: ##frontier#1950_use_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7e160bd338b942e892292f8b7dd79da5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v22,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 26
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_stored#2057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2021 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2022 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #push_pull_condition#2022, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e5fc4be0b06742de8a2a006a8cfb1e7a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21[] := (max(min((finch_size(v0,0) - v1[]),finch_size(v2,0)),1) * max(min(finch_size(v3,0),v4[]),1))
        v22[] := (max(min(finch_size(v3,0),finch_size(v5,0)),1) * max(min((finch_size(v0,0) - v1[]),v6[]),1))
        v23[] := (v21[] <= v22[])
        return v7,v8,v4,v9,v10,v11,v12,v13,v2,v6,v14,v3,v15,v23,v16,v17,v5,v18,v19,v20,v0
    end
end)

# block kernel 27
# arguments: #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#3396 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_f5490824b10f4399a2022506c943f520(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= false
        for v33 = 1:v23
            if isequal(v2[v33],false)
                v21 .= false
                for v34 = 1:v22
                    v21[] |= Finch.and(Finch.and(v0[v34],v1[v34,v33]),!(v2[v33]))
                end
                v20[v33] |= v21[]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v1,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19,v2
    end
end)

# block kernel 28
# arguments: #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_b2d5870c3ce5410fb312bd6c24af0a16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                for v33 = 1:v23
                    v20[v33] |= Finch.and(Finch.and(v0[v32],v1[v33,v32]),!(v2[Finch.follow(v33)]))
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v11,v12,v13,v0,v14,v15,v16,v1,v17,v18,v19,v2
    end
end)

# block kernel 29
# arguments: ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_nnz#1979 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1950_use_dense#1977 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#1950_to_sparse#1978 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_to_sparse#1978, ##frontier#1950_use_dense#1977, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
# reuses kernel_47a97263b78e46da990dc2feca0e604a

# block kernel 30
# arguments: ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_use_dense#1977 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_use_dense#1977, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
# reuses kernel_05baa17cf85941569e9d2eb8cd55790b

# block kernel 31
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_stored#2058 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2027 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2028 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier_alt#1956, #frontier_in_dense#1958, #push_pull_condition#2028, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3d49b6f283be4b66893442a0c0e0d69e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21[] := (max(min((finch_size(v0,0) - v1[]),finch_size(v2,0)),1) * max(min(finch_size(v3,0),v4[]),1))
        v22[] := (max(min(finch_size(v3,0),finch_size(v5,0)),1) * max(min((finch_size(v0,0) - v1[]),v6[]),1))
        v23[] := (v21[] <= v22[])
        return v7,v8,v9,v4,v10,v11,v12,v13,v14,v2,v6,v3,v15,v23,v16,v17,v5,v18,v19,v20,v0
    end
end)

# block kernel 32
# arguments: #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#3683 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_34e94b5f45db4309a7ce4bd91ff63e00(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= false
        for v33 = 1:v23
            if isequal(v2[v33],false)
                v21 .= false
                for v34 = 1:v22
                    v21[] |= Finch.and(Finch.and(v0[v34],v1[v34,v33]),!(v2[v33]))
                end
                if !isequal(v21[],false)
                    v20[v33] |= v21[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v20,v0,v13,v14,v15,v16,v17,v18,v19,v2
    end
end)

# block kernel 33
# arguments: #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_48a1fc17f5e3444e8c299fbf9aad5d8c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                for v33 = 1:v23
                    if !isequal(Finch.and(Finch.and(v0[v32],v1[v33,v32]),!(v2[Finch.follow(v33)])),false)
                        v20[v33] |= Finch.and(Finch.and(v0[v32],v1[v33,v32]),!(v2[Finch.follow(v33)]))
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v20,v0,v14,v15,v16,v1,v17,v18,v19,v2
    end
end)

# block kernel 34
# arguments: ##frontier#1950_stored#1980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_use_dense#1977 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_use_dense#1977, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
# reuses kernel_58721e6a6dbb4598a8848166bd1cb314

# block kernel 35
# arguments: #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_use_dense#1977 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_use_dense#1977, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
# reuses kernel_ae2ad425f4194628bc81f4b58f2e3143

# block kernel 36
# arguments: ##frontier#1950_use_dense#1977 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
# reuses kernel_7e160bd338b942e892292f8b7dd79da5

# block kernel 37
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = 1
    Finch.@finch_kernel function kernel_53eeb3ab515646a29823383e169f581c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        for v33 = 1:v23
            v0[v33] |= (v1[v33] * v2[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v1,v0,v2,v21
    end
end)

# block kernel 38
# arguments: #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_use_dense#1968 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_use_dense#1968, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
    Finch.@finch_kernel function kernel_56d3f611eb854767863bcbbe4b0a0fca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        for v33 = 1:v23
            v0[v33] |= v1[v33]
        end
        v21[] := true
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0,v21,v17,v1,v18,v19,v20
    end
end)

# block kernel 39
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = 1
    Finch.@finch_kernel function kernel_430b376865f7492cace759ad5fc64848(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        for v32 = 1:v22
            if !isequal(v1[v32],false)
                v0[v32] |= v1[v32]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v1,v19,v20,v0
    end
end)

# block kernel 40
# arguments: #visited_stored#1969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#1968 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_use_dense#1968, G, frontier, level, level_idx, visited
# reuses kernel_2f1d78f31ea04d68a4a7b1f471a7e3fd

# block kernel 41
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_use_dense#1968 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_use_dense#1968, G, frontier, level, level_idx, visited
# reuses kernel_ed172ba7610d4437993c35bdc8fc5735

# block kernel 42
# arguments: #visited_use_dense#1968 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, #visited_use_dense#1968, G, frontier, level, level_idx, visited
# reuses kernel_2d765b9ff93147f997ef6535c270b8f7

# block kernel 43
# arguments: #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#2030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2034 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2035 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #push_pull_condition#2035, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bc43745c051c41e2a25131d7963b2bd0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v22[] := (max(min(v2[],finch_size(v4,0)),1) * max(min(finch_size(v0,0),v5[]),1))
        v23[] := (v21[] <= v22[])
        return v6,v7,v8,v9,v3,v10,v11,v12,v1,v5,v13,v14,v15,v23,v0,v16,v4,v17,v18,v19,v20
    end
end)

# block kernel 44
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#4304 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_a338d63e4f2544da9a308becf06f2d58(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= false
        for v33 = 1:v23
            if isequal(v2[v33],false)
                v21 .= false
                for v34 = 1:v22
                    v21[] |= Finch.and(Finch.and(v0[Finch.follow(v34)],v1[v34,v33]),!(v2[v33]))
                end
                v20[v33] |= v21[]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v1,v11,v12,v13,v14,v2,v15,v16,v0,v17,v18,v19
    end
end)

# block kernel 45
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_263b1eea5dfe46bd888fbec14e74212b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                for v33 = 1:v23
                    v20[v33] |= Finch.and(Finch.and(v0[v32],v1[v33,v32]),!(v2[v33]))
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v11,v12,v13,v14,v15,v2,v16,v1,v0,v17,v18,v19
    end
end)

# block kernel 46
# arguments: ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_nnz#1983 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1950_use_dense#1981 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#1950_to_sparse#1982 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_to_sparse#1982, ##frontier#1950_use_dense#1981, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
# reuses kernel_47a97263b78e46da990dc2feca0e604a

# block kernel 47
# arguments: ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_use_dense#1981 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_use_dense#1981, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
# reuses kernel_05baa17cf85941569e9d2eb8cd55790b

# block kernel 48
# arguments: #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#2037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2040 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2042 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier_alt#1956, #frontier_in_dense#1958, #push_pull_condition#2042, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_14fbbb4ba87c4026b4ca29a6f735e5c0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v22[] := (max(min(v2[],finch_size(v4,0)),1) * max(min(finch_size(v0,0),v5[]),1))
        v23[] := (v21[] <= v22[])
        return v6,v7,v8,v9,v10,v3,v11,v12,v13,v1,v5,v14,v15,v23,v0,v16,v4,v17,v18,v19,v20
    end
end)

# block kernel 49
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#4591 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_6f5da3fa0b39422c875069da5231670c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= false
        for v33 = 1:v23
            if isequal(v2[v33],false)
                v21 .= false
                for v34 = 1:v22
                    v21[] |= Finch.and(Finch.and(v0[Finch.follow(v34)],v1[v34,v33]),!(v2[v33]))
                end
                if !isequal(v21[],false)
                    v20[v33] |= v21[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v20,v13,v14,v2,v15,v16,v0,v17,v18,v19
    end
end)

# block kernel 50
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_4a1c1ef4af474bd98e7ad4ec58480c7c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                for v33 = 1:v23
                    if !isequal(Finch.and(Finch.and(v0[v32],v1[v33,v32]),!(v2[v33])),false)
                        v20[v33] |= Finch.and(Finch.and(v0[v32],v1[v33,v32]),!(v2[v33]))
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v20,v14,v15,v2,v16,v1,v0,v17,v18,v19
    end
end)

# block kernel 51
# arguments: ##frontier#1950_stored#1984 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_use_dense#1981 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_use_dense#1981, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
# reuses kernel_58721e6a6dbb4598a8848166bd1cb314

# block kernel 52
# arguments: #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_use_dense#1981 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_use_dense#1981, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
# reuses kernel_ae2ad425f4194628bc81f4b58f2e3143

# block kernel 53
# arguments: ##frontier#1950_use_dense#1981 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
# reuses kernel_7e160bd338b942e892292f8b7dd79da5

# block kernel 54
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_stored#2059 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#2044 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2048 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2049 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #push_pull_condition#2049, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fc12640ac4e243e59051d57c0bc7ee1b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22[] := (max(min((finch_size(v0,0) - v1[]),finch_size(v2,0)),1) * max(min(v3[],v4[]),1))
        v23[] := (max(min(v3[],finch_size(v5,0)),1) * max(min((finch_size(v0,0) - v1[]),v6[]),1))
        v24[] := (v22[] <= v23[])
        return v7,v8,v9,v10,v11,v12,v4,v13,v2,v6,v14,v15,v16,v24,v17,v18,v5,v19,v20,v21,v0
    end
end)

# block kernel 55
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#4934 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_29804f8ec4bb41d992019bc27bdd26f3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= false
        for v33 = 1:v23
            if isequal(v2[v33],false)
                v21 .= false
                for v34 = 1:v22
                    v21[] |= Finch.and(Finch.and(v0[Finch.follow(v34)],v1[v34,v33]),!(v2[v33]))
                end
                v20[v33] |= v21[]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v1,v11,v12,v13,v14,v15,v16,v17,v0,v18,v19,v2
    end
end)

# block kernel 56
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_1b64592dd8974dbd87c1a00cd495762e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                for v33 = 1:v23
                    v20[v33] |= Finch.and(Finch.and(v0[v32],v1[v33,v32]),!(v2[Finch.follow(v33)]))
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v20,v11,v12,v13,v14,v15,v16,v17,v1,v0,v18,v19,v2
    end
end)

# block kernel 57
# arguments: ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_nnz#1987 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1950_use_dense#1985 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#1950_to_sparse#1986 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_to_sparse#1986, ##frontier#1950_use_dense#1985, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
# reuses kernel_47a97263b78e46da990dc2feca0e604a

# block kernel 58
# arguments: ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_use_dense#1985 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_use_dense#1985, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
# reuses kernel_05baa17cf85941569e9d2eb8cd55790b

# block kernel 59
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_stored#2060 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#2051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2054 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2056 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier_alt#1956, #frontier_in_dense#1958, #push_pull_condition#2056, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ea4ec0e971334cfe96eb13ff036f78db(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22[] := (max(min((finch_size(v0,0) - v1[]),finch_size(v2,0)),1) * max(min(v3[],v4[]),1))
        v23[] := (max(min(v3[],finch_size(v5,0)),1) * max(min((finch_size(v0,0) - v1[]),v6[]),1))
        v24[] := (v22[] <= v23[])
        return v7,v8,v9,v10,v11,v12,v13,v4,v14,v2,v6,v15,v16,v24,v17,v18,v5,v19,v20,v21,v0
    end
end)

# block kernel 60
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#5223 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.ShortCircuitScalar{false, Bool}()
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_22daacc488d540a4b587d48874c694b4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= false
        for v33 = 1:v23
            if isequal(v2[v33],false)
                v21 .= false
                for v34 = 1:v22
                    v21[] |= Finch.and(Finch.and(v0[Finch.follow(v34)],v1[v34,v33]),!(v2[v33]))
                end
                if !isequal(v21[],false)
                    v20[v33] |= v21[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v20,v13,v14,v15,v16,v17,v0,v18,v19,v2
    end
end)

# block kernel 61
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_882c24089fa542d78cf2fe9bc8b0c730(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                for v33 = 1:v23
                    if !isequal(Finch.and(Finch.and(v0[v32],v1[v33,v32]),!(v2[Finch.follow(v33)])),false)
                        v20[v33] |= Finch.and(Finch.and(v0[v32],v1[v33,v32]),!(v2[Finch.follow(v33)]))
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v20,v14,v15,v16,v17,v1,v0,v18,v19,v2
    end
end)

# block kernel 62
# arguments: ##frontier#1950_stored#1988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_use_dense#1985 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_use_dense#1985, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
# reuses kernel_58721e6a6dbb4598a8848166bd1cb314

# block kernel 63
# arguments: #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_use_dense#1985 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_use_dense#1985, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
# reuses kernel_ae2ad425f4194628bc81f4b58f2e3143

# block kernel 64
# arguments: ##frontier#1950_use_dense#1985 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
# reuses kernel_7e160bd338b942e892292f8b7dd79da5

# block kernel 65
# arguments: ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#1961 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#1960 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_to_sparse#1960, #frontier_use_dense#1959, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
    Finch.@finch_kernel function kernel_4b87110e745249559f99571a3af785fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        for v35 = 1:v24
            v20[v35] <<Finch.initwrite(false)>>= v0[v35]
        end
        v21 .= 0
        for v36 = 1:v24
            v21[] += !isequal(v0[v36],false)
        end
        v22[] := (v21[] > (0.1 * finch_size(v20,0)))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v20,v23,v22,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 66
# arguments: ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_use_dense#1959, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
    Finch.@finch_kernel function kernel_40043de660754026874590acf13cc4e1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            if !isequal(v0[v33],false)
                v21[v33] <<Finch.initwrite(false)>>= v0[v33]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21,v18,v19,v20
    end
end)

# block kernel 67
# arguments: ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_20060e571e51443ca3877f9a72a9d511(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                v20[v32] <<Finch.initwrite(false)>>= v0[v32]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15,v16,v20,v17,v18,v19
    end
end)

# block kernel 68
# arguments: #frontier_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_use_dense#1959, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1e48519637a54b4fa04ef42860957f36(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22,v16,v17,v18,v1,v19,v20,v21
    end
end)

# block kernel 69
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_use_dense#1959, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = 1
    Finch.@finch_kernel function kernel_7126e1c9a9604c97a8c1fdc6d3a9fa0e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            v21[v33] <<Finch.initwrite(false)>>= v0[v33]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v21,v14,v15,v16,v17,v0,v18,v19,v20
    end
end)

# block kernel 70
# arguments: #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#1961 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#1960 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_to_sparse#1960, #frontier_use_dense#1959, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_6f0e989097834b63a3ba183df51c67cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v34)
        v20 .= false
        for v35 = 1:v24
            v20[v35] <<Finch.initwrite(false)>>= v0[v35]
        end
        v21 .= 0
        for v36 = 1:v34
            v21[] += !isequal(v20[v36],false)
        end
        v22[] := (v21[] > (0.1 * finch_size(v20,0)))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v20,v23,v22,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 71
# arguments: #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_use_dense#1959, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
    Finch.@finch_kernel function kernel_c91a694919b44cff8f7e4a23756d7b48(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            if !isequal(v0[v33],false)
                v21[v33] <<Finch.initwrite(false)>>= v0[v33]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v21,v18,v19,v20
    end
end)

# block kernel 72
# arguments: #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_daa98729723c4b03a9660237ce6d69eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v32 = 1:v21
            if !isequal(v0[v32],false)
                v20[v32] <<Finch.initwrite(false)>>= v0[v32]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v20,v17,v18,v19
    end
end)

# block kernel 73
# arguments: #frontier_stored#1962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_use_dense#1959, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
# reuses kernel_1e48519637a54b4fa04ef42860957f36

# block kernel 74
# arguments: #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_use_dense#1959, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = 1
    Finch.@finch_kernel function kernel_9175213bc1704f67894747f49c091e55(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            v21[v33] <<Finch.initwrite(false)>>= v0[v33]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 75
# arguments: #frontier_use_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #frontier_use_dense#1959, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4e52a4e1bff4410daeddc5e6f09e2e94(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22,v0,v16,v17,v18,v19,v20,v1,v21
    end
end)

# block kernel 76
# arguments: #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
    Finch.@finch_kernel function kernel_e93aa7d1cda74cfa9e3f2b2ebd2cb7ed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22 .= false
        for v34 = 1:v23
            v22[] |= v0[v34]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v18,v19,v20,v22,v21
    end
end)

# block kernel 77
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2005_stored#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2011_stored#2012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2017_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2029_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2036_stored#2038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2043_stored#2045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2050_stored#2052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1950_alt#1970 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1950_in_dense#1972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2005 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1950 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1956 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1958 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1963 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2005_stored#2006, ##G_T#2011_stored#2012, ##G_T#2017_stored#2018, ##G_T#2023_stored#2024, ##G_T#2029_stored#2031, ##G_T#2036_stored#2038, ##G_T#2043_stored#2045, ##G_T#2050_stored#2052, ##frontier#1950_alt#1970, ##frontier#1950_in_dense#1972, #G_T#2005, #G_stored#2007, #frontier#1950, #frontier_alt#1956, #frontier_in_dense#1958, #visited_alt#1963, #visited_in_dense#1965, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
    Finch.@finch_kernel function kernel_968fc9f6162e46a6917d78e1ed8a6341(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22 .= false
        for v34 = 1:v23
            v22[] |= v0[v34]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v0,v19,v20,v22,v21
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))

function bfs(G, source)
    local _init_arg_1951, frontier, _init_arg_1952, level, _init_arg_1953, visited, level_idx, nonempty, _init_arg_1954, _frontier_1950, _init_arg_1957, _frontier_alt_1956, _frontier_in_dense_1958, _init_arg_1964, _visited_alt_1963, _visited_in_dense_1965, _init_arg_1971, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _visited_use_dense_1966, _visited_stored_1967, _push_pull_cost_2008, _push_pull_cost_2009, _push_pull_condition_2010, _short_circuit_2826, __frontier_1950_nnz_1975, __frontier_1950_use_dense_1973, __frontier_1950_to_sparse_1974, _push_pull_cost_2014, _push_pull_cost_2015, _push_pull_condition_2016, _short_circuit_3055, __frontier_1950_stored_1976, _visited_stored_2057, _push_pull_cost_2020, _push_pull_cost_2021, _push_pull_condition_2022, _short_circuit_3396, __frontier_1950_nnz_1979, __frontier_1950_use_dense_1977, __frontier_1950_to_sparse_1978, _visited_stored_2058, _push_pull_cost_2026, _push_pull_cost_2027, _push_pull_condition_2028, _short_circuit_3683, __frontier_1950_stored_1980, _visited_use_dense_1968, _visited_stored_1969, _frontier_stored_2030, _push_pull_cost_2033, _push_pull_cost_2034, _push_pull_condition_2035, _short_circuit_4304, __frontier_1950_nnz_1983, __frontier_1950_use_dense_1981, __frontier_1950_to_sparse_1982, _frontier_stored_2037, _push_pull_cost_2040, _push_pull_cost_2041, _push_pull_condition_2042, _short_circuit_4591, __frontier_1950_stored_1984, _visited_stored_2059, _frontier_stored_2044, _push_pull_cost_2047, _push_pull_cost_2048, _push_pull_condition_2049, _short_circuit_4934, __frontier_1950_nnz_1987, __frontier_1950_use_dense_1985, __frontier_1950_to_sparse_1986, _visited_stored_2060, _frontier_stored_2051, _push_pull_cost_2054, _push_pull_cost_2055, _push_pull_condition_2056, _short_circuit_5223, __frontier_1950_stored_1988, _frontier_nnz_1961, _frontier_use_dense_1959, _frontier_to_sparse_1960, _frontier_stored_1962
    glam_args = (G, source, )
    _init_arg_1951 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1951, G, source, ) = kernel_4630208918b4465ba925cddd381111ed(G, source, _init_arg_1951)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1951[]))), Int(_init_arg_1951[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1951[])), Finch.PlusOneVector(Int64[])))
    _init_arg_1951 = glam_release!(_init_arg_1951, glam_args)
    _init_arg_1952 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1952, G, frontier, ) = kernel_1e6d5a6f1325427bb254616f5ac8f879(frontier, source, G, _init_arg_1952)
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_1952[]))), Int(_init_arg_1952[])))
    _init_arg_1952 = glam_release!(_init_arg_1952, glam_args)
    _init_arg_1953 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1953, G, frontier, level, ) = kernel_53959f3a5d8c4fffb47833bd87e02272(G, frontier, level, _init_arg_1953)
    visited = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1953[]))), Int(_init_arg_1953[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1953[])), Finch.PlusOneVector(Int64[])))
    _init_arg_1953 = glam_release!(_init_arg_1953, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_1954 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1954, G, frontier, level, level_idx, nonempty, visited, ) = kernel_12c087911a0843afaa613bae25a7af97(frontier, G, level, visited, level_idx, nonempty, _init_arg_1954)
    _frontier_1950 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1954[]))), Int(_init_arg_1954[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1954[])), Finch.PlusOneVector(Int64[])))
    _init_arg_1954 = glam_release!(_init_arg_1954, glam_args)
    _init_arg_1957 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_1950, _init_arg_1957, G, frontier, level, level_idx, nonempty, visited, ) = kernel_00dd17b6bb744fdfb41cc1c3d7629554(frontier, _frontier_1950, G, level, level_idx, nonempty, visited, _init_arg_1957)
    _frontier_alt_1956 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1957[]))), Int(_init_arg_1957[])))
    _init_arg_1957 = glam_release!(_init_arg_1957, glam_args)
    _frontier_in_dense_1958 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_1964 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _init_arg_1964, G, frontier, level, level_idx, nonempty, visited, ) = kernel_dae2e6400c5f4e77be33d345fde04aae(visited, _frontier_1950, _frontier_alt_1956, G, frontier, level, level_idx, nonempty, _frontier_in_dense_1958, _init_arg_1964)
    _visited_alt_1963 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1964[]))), Int(_init_arg_1964[])))
    _init_arg_1964 = glam_release!(_init_arg_1964, glam_args)
    _visited_in_dense_1965 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_1971 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_alt_1956, _frontier_in_dense_1958, _init_arg_1971, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, nonempty, visited, ) = kernel_871a9beb26c14fe5a98bbc9f4a5c2951(_frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, G, frontier, level, level_idx, nonempty, visited, _visited_in_dense_1965, _init_arg_1971)
    _frontier_1950 = glam_release!(_frontier_1950, glam_args)
    __frontier_1950_alt_1970 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1971[]))), Int(_init_arg_1971[])))
    _init_arg_1971 = glam_release!(_init_arg_1971, glam_args)
    __frontier_1950_in_dense_1972 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, nonempty, visited, ) = kernel_0a93369440da4dcab2c6054caed90d0f(__frontier_1950_alt_1970, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, nonempty, visited, __frontier_1950_in_dense_1972)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        _frontier_1950 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(level, 0), ))
        nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, nonempty, visited, ) = kernel_c48d2659eeaf4fe8844041028c1f9043(level, frontier, level_idx, visited, G, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, _frontier_1950, nonempty, finch_size(frontier, 0), finch_size(G, 1), finch_size(_frontier_1950, 0))
        _G_T_2005 = glam_transpose(G, (1, 0,))
        _G_stored_2007 = glam_dimension_size(G, 1)
        __G_T_2005_stored_2006 = glam_dimension_size(_G_T_2005, 1)
        __G_T_2011_stored_2012 = glam_dimension_size(_G_T_2005, 1)
        __G_T_2017_stored_2018 = glam_dimension_size(_G_T_2005, 1)
        __G_T_2023_stored_2024 = glam_dimension_size(_G_T_2005, 1)
        __G_T_2029_stored_2031 = glam_dimension_size(_G_T_2005, 1)
        __G_T_2036_stored_2038 = glam_dimension_size(_G_T_2005, 1)
        __G_T_2043_stored_2045 = glam_dimension_size(_G_T_2005, 1)
        __G_T_2050_stored_2052 = glam_dimension_size(_G_T_2005, 1)
        while nonempty[]
            nonempty = glam_release!(nonempty, glam_args)
            if _frontier_in_dense_1958[]
                (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_d6114217ba29440c888c58349d7a8cee(level, _frontier_alt_1956, level_idx, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, visited, finch_size(_frontier_alt_1956, 0))
                if _visited_in_dense_1965[]
                    _visited_in_dense_1965 = glam_release!(_visited_in_dense_1965, glam_args)
                    _visited_use_dense_1966 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_use_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_d8a694570de241789922602678ef9cd3(_visited_alt_1963, _frontier_alt_1956, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_in_dense_1958, G, frontier, level, level_idx, visited, _visited_use_dense_1966, finch_size(_frontier_alt_1956, 0))
                else
                    _visited_in_dense_1965 = glam_release!(_visited_in_dense_1965, glam_args)
                    (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, G, frontier, level, level_idx, visited, ) = kernel_a9fca4474b2e4e7283d631b174807bd6(visited, _frontier_alt_1956, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_in_dense_1958, _visited_alt_1963, G, frontier, level, level_idx, finch_size(_frontier_alt_1956, 0))
                    _visited_stored_1967 = glam_dimension_size(visited, 0)
                    _visited_use_dense_1966 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_use_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_2f1d78f31ea04d68a4a7b1f471a7e3fd(_visited_stored_1967, visited, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, G, frontier, level, level_idx, _visited_use_dense_1966)
                    _visited_stored_1967 = glam_release!(_visited_stored_1967, glam_args)
                    if _visited_use_dense_1966[]
                        _visited_alt_1963 = glam_release!(_visited_alt_1963, glam_args)
                        _visited_alt_1963 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), ))
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_use_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_ed172ba7610d4437993c35bdc8fc5735(visited, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_use_dense_1966, G, frontier, level, level_idx, _visited_alt_1963, finch_size(visited, 0))
                    end
                end
                _visited_in_dense_1965 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, _visited_use_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_2d765b9ff93147f997ef6535c270b8f7(_visited_use_dense_1966, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, G, frontier, level, level_idx, visited, _visited_in_dense_1965)
                if _visited_use_dense_1966[]
                    _visited_use_dense_1966 = glam_release!(_visited_use_dense_1966, glam_args)
                    if __frontier_1950_in_dense_1972[]
                        __frontier_1950_in_dense_1972 = glam_release!(__frontier_1950_in_dense_1972, glam_args)
                        _push_pull_cost_2008 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2009 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2010 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _push_pull_condition_2010, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_7aab05f315974a5a916d22bbec5e3020(_visited_alt_1963, _G_T_2005, _frontier_alt_1956, __G_T_2005_stored_2006, G, _G_stored_2007, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _frontier_1950, _frontier_in_dense_1958, _visited_in_dense_1965, frontier, level, level_idx, visited, _push_pull_cost_2008, _push_pull_cost_2009, _push_pull_condition_2010)
                        __frontier_1950_alt_1970 = glam_release!(__frontier_1950_alt_1970, glam_args)
                        _push_pull_cost_2008 = glam_release!(_push_pull_cost_2008, glam_args)
                        _push_pull_cost_2009 = glam_release!(_push_pull_cost_2009, glam_args)
                        if _push_pull_condition_2010[]
                            _push_pull_condition_2010 = glam_release!(_push_pull_condition_2010, glam_args)
                            __frontier_1950_alt_1970 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2005, 0), ))
                            _short_circuit_2826 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_155b0b3e61d74a609f0a02f97edd2726(_frontier_alt_1956, _G_T_2005, _visited_alt_1963, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _G_stored_2007, _frontier_1950, _frontier_in_dense_1958, _visited_in_dense_1965, G, frontier, level, level_idx, visited, __frontier_1950_alt_1970, _short_circuit_2826, finch_size(_frontier_alt_1956, 0), finch_size(_G_T_2005, 0))
                            _short_circuit_2826 = glam_release!(_short_circuit_2826, glam_args)
                        else
                            _push_pull_condition_2010 = glam_release!(_push_pull_condition_2010, glam_args)
                            __frontier_1950_alt_1970 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_2401e3a028a347adb0ba2410f057fad6(_frontier_alt_1956, G, _visited_alt_1963, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_in_dense_1958, _visited_in_dense_1965, frontier, level, level_idx, visited, __frontier_1950_alt_1970, finch_size(_frontier_alt_1956, 0), finch_size(G, 1))
                        end
                        __frontier_1950_nnz_1975 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_1950_use_dense_1973 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_1950_to_sparse_1974 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_to_sparse_1974, __frontier_1950_use_dense_1973, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_47a97263b78e46da990dc2feca0e604a(__frontier_1950_alt_1970, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, __frontier_1950_nnz_1975, __frontier_1950_use_dense_1973, __frontier_1950_to_sparse_1974, finch_size(__frontier_1950_alt_1970, 0))
                        __frontier_1950_nnz_1975 = glam_release!(__frontier_1950_nnz_1975, glam_args)
                        if __frontier_1950_to_sparse_1974[]
                            __frontier_1950_to_sparse_1974 = glam_release!(__frontier_1950_to_sparse_1974, glam_args)
                            _frontier_1950 = glam_release!(_frontier_1950, glam_args)
                            _frontier_1950 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_1950_alt_1970, 0), ))
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_use_dense_1973, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_05baa17cf85941569e9d2eb8cd55790b(__frontier_1950_alt_1970, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_use_dense_1973, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, _frontier_1950, finch_size(__frontier_1950_alt_1970, 0))
                        else
                            __frontier_1950_to_sparse_1974 = glam_release!(__frontier_1950_to_sparse_1974, glam_args)
                        end
                    else
                        __frontier_1950_in_dense_1972 = glam_release!(__frontier_1950_in_dense_1972, glam_args)
                        _push_pull_cost_2014 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2015 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2016 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _push_pull_condition_2016, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_99b275aaa0cd4e17a14c37b396ca59e7(_visited_alt_1963, _G_T_2005, _frontier_alt_1956, __G_T_2011_stored_2012, G, _G_stored_2007, __G_T_2005_stored_2006, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _frontier_in_dense_1958, _visited_in_dense_1965, frontier, level, level_idx, visited, _push_pull_cost_2014, _push_pull_cost_2015, _push_pull_condition_2016)
                        _frontier_1950 = glam_release!(_frontier_1950, glam_args)
                        _push_pull_cost_2014 = glam_release!(_push_pull_cost_2014, glam_args)
                        _push_pull_cost_2015 = glam_release!(_push_pull_cost_2015, glam_args)
                        if _push_pull_condition_2016[]
                            _push_pull_condition_2016 = glam_release!(_push_pull_condition_2016, glam_args)
                            _frontier_1950 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_2005, 0), ))
                            _short_circuit_3055 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_83a0d4fb85274f1d8412fc94f0eb401e(_frontier_alt_1956, _G_T_2005, _visited_alt_1963, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_stored_2007, _frontier_in_dense_1958, _visited_in_dense_1965, G, frontier, level, level_idx, visited, _frontier_1950, _short_circuit_3055, finch_size(_frontier_alt_1956, 0), finch_size(_G_T_2005, 0))
                            _short_circuit_3055 = glam_release!(_short_circuit_3055, glam_args)
                        else
                            _push_pull_condition_2016 = glam_release!(_push_pull_condition_2016, glam_args)
                            _frontier_1950 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_f8998519068d4f66970142afaeaf0c25(_frontier_alt_1956, G, _visited_alt_1963, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_in_dense_1958, _visited_in_dense_1965, frontier, level, level_idx, visited, _frontier_1950, finch_size(_frontier_alt_1956, 0), finch_size(G, 1))
                        end
                        __frontier_1950_stored_1976 = glam_dimension_size(_frontier_1950, 0)
                        __frontier_1950_use_dense_1973 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_use_dense_1973, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_58721e6a6dbb4598a8848166bd1cb314(__frontier_1950_stored_1976, _frontier_1950, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, __frontier_1950_use_dense_1973)
                        __frontier_1950_stored_1976 = glam_release!(__frontier_1950_stored_1976, glam_args)
                        if __frontier_1950_use_dense_1973[]
                            __frontier_1950_alt_1970 = glam_release!(__frontier_1950_alt_1970, glam_args)
                            __frontier_1950_alt_1970 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1950, 0), ))
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_use_dense_1973, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_ae2ad425f4194628bc81f4b58f2e3143(_frontier_1950, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_use_dense_1973, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, __frontier_1950_alt_1970, finch_size(_frontier_1950, 0))
                        end
                    end
                    __frontier_1950_in_dense_1972 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_7e160bd338b942e892292f8b7dd79da5(__frontier_1950_use_dense_1973, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, __frontier_1950_in_dense_1972)
                    __frontier_1950_use_dense_1973 = glam_release!(__frontier_1950_use_dense_1973, glam_args)
                else
                    _visited_use_dense_1966 = glam_release!(_visited_use_dense_1966, glam_args)
                    if __frontier_1950_in_dense_1972[]
                        __frontier_1950_in_dense_1972 = glam_release!(__frontier_1950_in_dense_1972, glam_args)
                        _visited_stored_2057 = glam_dimension_size(visited, 0)
                        __frontier_1950_alt_1970 = glam_release!(__frontier_1950_alt_1970, glam_args)
                        _push_pull_cost_2020 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2021 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2022 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _push_pull_condition_2022, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_e5fc4be0b06742de8a2a006a8cfb1e7a(visited, _visited_stored_2057, _G_T_2005, _frontier_alt_1956, __G_T_2017_stored_2018, G, _G_stored_2007, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _frontier_1950, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, frontier, level, level_idx, _push_pull_cost_2020, _push_pull_cost_2021, _push_pull_condition_2022)
                        _push_pull_cost_2020 = glam_release!(_push_pull_cost_2020, glam_args)
                        _push_pull_cost_2021 = glam_release!(_push_pull_cost_2021, glam_args)
                        _visited_stored_2057 = glam_release!(_visited_stored_2057, glam_args)
                        if _push_pull_condition_2022[]
                            _push_pull_condition_2022 = glam_release!(_push_pull_condition_2022, glam_args)
                            __frontier_1950_alt_1970 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2005, 0), ))
                            _short_circuit_3396 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_f5490824b10f4399a2022506c943f520(_frontier_alt_1956, _G_T_2005, visited, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _G_stored_2007, _frontier_1950, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, __frontier_1950_alt_1970, _short_circuit_3396, finch_size(_frontier_alt_1956, 0), finch_size(_G_T_2005, 0))
                            _short_circuit_3396 = glam_release!(_short_circuit_3396, glam_args)
                        else
                            _push_pull_condition_2022 = glam_release!(_push_pull_condition_2022, glam_args)
                            __frontier_1950_alt_1970 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_b2d5870c3ce5410fb312bd6c24af0a16(_frontier_alt_1956, G, visited, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, frontier, level, level_idx, __frontier_1950_alt_1970, finch_size(_frontier_alt_1956, 0), finch_size(G, 1))
                        end
                        __frontier_1950_nnz_1979 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_1950_use_dense_1977 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_1950_to_sparse_1978 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_to_sparse_1978, __frontier_1950_use_dense_1977, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_47a97263b78e46da990dc2feca0e604a(__frontier_1950_alt_1970, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, __frontier_1950_nnz_1979, __frontier_1950_use_dense_1977, __frontier_1950_to_sparse_1978, finch_size(__frontier_1950_alt_1970, 0))
                        __frontier_1950_nnz_1979 = glam_release!(__frontier_1950_nnz_1979, glam_args)
                        if __frontier_1950_to_sparse_1978[]
                            __frontier_1950_to_sparse_1978 = glam_release!(__frontier_1950_to_sparse_1978, glam_args)
                            _frontier_1950 = glam_release!(_frontier_1950, glam_args)
                            _frontier_1950 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_1950_alt_1970, 0), ))
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_use_dense_1977, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_05baa17cf85941569e9d2eb8cd55790b(__frontier_1950_alt_1970, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_use_dense_1977, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, _frontier_1950, finch_size(__frontier_1950_alt_1970, 0))
                        else
                            __frontier_1950_to_sparse_1978 = glam_release!(__frontier_1950_to_sparse_1978, glam_args)
                        end
                    else
                        __frontier_1950_in_dense_1972 = glam_release!(__frontier_1950_in_dense_1972, glam_args)
                        _visited_stored_2058 = glam_dimension_size(visited, 0)
                        _frontier_1950 = glam_release!(_frontier_1950, glam_args)
                        _push_pull_cost_2026 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2027 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2028 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _push_pull_condition_2028, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_3d49b6f283be4b66893442a0c0e0d69e(visited, _visited_stored_2058, _G_T_2005, _frontier_alt_1956, __G_T_2023_stored_2024, G, _G_stored_2007, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, frontier, level, level_idx, _push_pull_cost_2026, _push_pull_cost_2027, _push_pull_condition_2028)
                        _push_pull_cost_2026 = glam_release!(_push_pull_cost_2026, glam_args)
                        _push_pull_cost_2027 = glam_release!(_push_pull_cost_2027, glam_args)
                        _visited_stored_2058 = glam_release!(_visited_stored_2058, glam_args)
                        if _push_pull_condition_2028[]
                            _push_pull_condition_2028 = glam_release!(_push_pull_condition_2028, glam_args)
                            _frontier_1950 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_2005, 0), ))
                            _short_circuit_3683 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_34e94b5f45db4309a7ce4bd91ff63e00(_frontier_alt_1956, _G_T_2005, visited, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_stored_2007, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, _frontier_1950, _short_circuit_3683, finch_size(_frontier_alt_1956, 0), finch_size(_G_T_2005, 0))
                            _short_circuit_3683 = glam_release!(_short_circuit_3683, glam_args)
                        else
                            _push_pull_condition_2028 = glam_release!(_push_pull_condition_2028, glam_args)
                            _frontier_1950 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_48a1fc17f5e3444e8c299fbf9aad5d8c(_frontier_alt_1956, G, visited, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, frontier, level, level_idx, _frontier_1950, finch_size(_frontier_alt_1956, 0), finch_size(G, 1))
                        end
                        __frontier_1950_stored_1980 = glam_dimension_size(_frontier_1950, 0)
                        __frontier_1950_use_dense_1977 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_use_dense_1977, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_58721e6a6dbb4598a8848166bd1cb314(__frontier_1950_stored_1980, _frontier_1950, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, __frontier_1950_use_dense_1977)
                        __frontier_1950_stored_1980 = glam_release!(__frontier_1950_stored_1980, glam_args)
                        if __frontier_1950_use_dense_1977[]
                            __frontier_1950_alt_1970 = glam_release!(__frontier_1950_alt_1970, glam_args)
                            __frontier_1950_alt_1970 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1950, 0), ))
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_use_dense_1977, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_ae2ad425f4194628bc81f4b58f2e3143(_frontier_1950, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_use_dense_1977, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, __frontier_1950_alt_1970, finch_size(_frontier_1950, 0))
                        end
                    end
                    __frontier_1950_in_dense_1972 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_7e160bd338b942e892292f8b7dd79da5(__frontier_1950_use_dense_1977, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, __frontier_1950_in_dense_1972)
                    __frontier_1950_use_dense_1977 = glam_release!(__frontier_1950_use_dense_1977, glam_args)
                end
            else
                (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_53eeb3ab515646a29823383e169f581c(level, frontier, level_idx, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, visited, finch_size(frontier, 0))
                if _visited_in_dense_1965[]
                    _visited_in_dense_1965 = glam_release!(_visited_in_dense_1965, glam_args)
                    _visited_use_dense_1968 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_use_dense_1968, G, frontier, level, level_idx, visited, ) = kernel_56d3f611eb854767863bcbbe4b0a0fca(_visited_alt_1963, frontier, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, G, level, level_idx, visited, _visited_use_dense_1968, finch_size(frontier, 0))
                else
                    _visited_in_dense_1965 = glam_release!(_visited_in_dense_1965, glam_args)
                    (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, G, frontier, level, level_idx, visited, ) = kernel_430b376865f7492cace759ad5fc64848(visited, frontier, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, G, level, level_idx, finch_size(frontier, 0))
                    _visited_stored_1969 = glam_dimension_size(visited, 0)
                    _visited_use_dense_1968 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_use_dense_1968, G, frontier, level, level_idx, visited, ) = kernel_2f1d78f31ea04d68a4a7b1f471a7e3fd(_visited_stored_1969, visited, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, G, frontier, level, level_idx, _visited_use_dense_1968)
                    _visited_stored_1969 = glam_release!(_visited_stored_1969, glam_args)
                    if _visited_use_dense_1968[]
                        _visited_alt_1963 = glam_release!(_visited_alt_1963, glam_args)
                        _visited_alt_1963 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), ))
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_use_dense_1968, G, frontier, level, level_idx, visited, ) = kernel_ed172ba7610d4437993c35bdc8fc5735(visited, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_use_dense_1968, G, frontier, level, level_idx, _visited_alt_1963, finch_size(visited, 0))
                    end
                end
                _visited_in_dense_1965 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, _visited_use_dense_1968, G, frontier, level, level_idx, visited, ) = kernel_2d765b9ff93147f997ef6535c270b8f7(_visited_use_dense_1968, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, G, frontier, level, level_idx, visited, _visited_in_dense_1965)
                if _visited_use_dense_1968[]
                    _visited_use_dense_1968 = glam_release!(_visited_use_dense_1968, glam_args)
                    if __frontier_1950_in_dense_1972[]
                        __frontier_1950_in_dense_1972 = glam_release!(__frontier_1950_in_dense_1972, glam_args)
                        _frontier_stored_2030 = glam_dimension_size(frontier, 0)
                        __frontier_1950_alt_1970 = glam_release!(__frontier_1950_alt_1970, glam_args)
                        _push_pull_cost_2033 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2034 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2035 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _push_pull_condition_2035, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_bc43745c051c41e2a25131d7963b2bd0(_visited_alt_1963, _G_T_2005, _frontier_stored_2030, __G_T_2029_stored_2031, G, _G_stored_2007, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_in_dense_1965, frontier, level, level_idx, visited, _push_pull_cost_2033, _push_pull_cost_2034, _push_pull_condition_2035)
                        _frontier_stored_2030 = glam_release!(_frontier_stored_2030, glam_args)
                        _push_pull_cost_2033 = glam_release!(_push_pull_cost_2033, glam_args)
                        _push_pull_cost_2034 = glam_release!(_push_pull_cost_2034, glam_args)
                        if _push_pull_condition_2035[]
                            _push_pull_condition_2035 = glam_release!(_push_pull_condition_2035, glam_args)
                            __frontier_1950_alt_1970 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2005, 0), ))
                            _short_circuit_4304 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_a338d63e4f2544da9a308becf06f2d58(frontier, _G_T_2005, _visited_alt_1963, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_in_dense_1965, G, level, level_idx, visited, __frontier_1950_alt_1970, _short_circuit_4304, finch_size(frontier, 0), finch_size(_G_T_2005, 0))
                            _short_circuit_4304 = glam_release!(_short_circuit_4304, glam_args)
                        else
                            _push_pull_condition_2035 = glam_release!(_push_pull_condition_2035, glam_args)
                            __frontier_1950_alt_1970 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_263b1eea5dfe46bd888fbec14e74212b(frontier, G, _visited_alt_1963, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_in_dense_1965, level, level_idx, visited, __frontier_1950_alt_1970, finch_size(frontier, 0), finch_size(G, 1))
                        end
                        __frontier_1950_nnz_1983 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_1950_use_dense_1981 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_1950_to_sparse_1982 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_to_sparse_1982, __frontier_1950_use_dense_1981, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_47a97263b78e46da990dc2feca0e604a(__frontier_1950_alt_1970, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, __frontier_1950_nnz_1983, __frontier_1950_use_dense_1981, __frontier_1950_to_sparse_1982, finch_size(__frontier_1950_alt_1970, 0))
                        __frontier_1950_nnz_1983 = glam_release!(__frontier_1950_nnz_1983, glam_args)
                        if __frontier_1950_to_sparse_1982[]
                            __frontier_1950_to_sparse_1982 = glam_release!(__frontier_1950_to_sparse_1982, glam_args)
                            _frontier_1950 = glam_release!(_frontier_1950, glam_args)
                            _frontier_1950 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_1950_alt_1970, 0), ))
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_use_dense_1981, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_05baa17cf85941569e9d2eb8cd55790b(__frontier_1950_alt_1970, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_use_dense_1981, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, _frontier_1950, finch_size(__frontier_1950_alt_1970, 0))
                        else
                            __frontier_1950_to_sparse_1982 = glam_release!(__frontier_1950_to_sparse_1982, glam_args)
                        end
                    else
                        __frontier_1950_in_dense_1972 = glam_release!(__frontier_1950_in_dense_1972, glam_args)
                        _frontier_stored_2037 = glam_dimension_size(frontier, 0)
                        _frontier_1950 = glam_release!(_frontier_1950, glam_args)
                        _push_pull_cost_2040 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2041 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2042 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _push_pull_condition_2042, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_14fbbb4ba87c4026b4ca29a6f735e5c0(_visited_alt_1963, _G_T_2005, _frontier_stored_2037, __G_T_2036_stored_2038, G, _G_stored_2007, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _frontier_alt_1956, _frontier_in_dense_1958, _visited_in_dense_1965, frontier, level, level_idx, visited, _push_pull_cost_2040, _push_pull_cost_2041, _push_pull_condition_2042)
                        _frontier_stored_2037 = glam_release!(_frontier_stored_2037, glam_args)
                        _push_pull_cost_2040 = glam_release!(_push_pull_cost_2040, glam_args)
                        _push_pull_cost_2041 = glam_release!(_push_pull_cost_2041, glam_args)
                        if _push_pull_condition_2042[]
                            _push_pull_condition_2042 = glam_release!(_push_pull_condition_2042, glam_args)
                            _frontier_1950 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_2005, 0), ))
                            _short_circuit_4591 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_6f5da3fa0b39422c875069da5231670c(frontier, _G_T_2005, _visited_alt_1963, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _visited_in_dense_1965, G, level, level_idx, visited, _frontier_1950, _short_circuit_4591, finch_size(frontier, 0), finch_size(_G_T_2005, 0))
                            _short_circuit_4591 = glam_release!(_short_circuit_4591, glam_args)
                        else
                            _push_pull_condition_2042 = glam_release!(_push_pull_condition_2042, glam_args)
                            _frontier_1950 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_4a1c1ef4af474bd98e7ad4ec58480c7c(frontier, G, _visited_alt_1963, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _visited_in_dense_1965, level, level_idx, visited, _frontier_1950, finch_size(frontier, 0), finch_size(G, 1))
                        end
                        __frontier_1950_stored_1984 = glam_dimension_size(_frontier_1950, 0)
                        __frontier_1950_use_dense_1981 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_use_dense_1981, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_58721e6a6dbb4598a8848166bd1cb314(__frontier_1950_stored_1984, _frontier_1950, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, __frontier_1950_use_dense_1981)
                        __frontier_1950_stored_1984 = glam_release!(__frontier_1950_stored_1984, glam_args)
                        if __frontier_1950_use_dense_1981[]
                            __frontier_1950_alt_1970 = glam_release!(__frontier_1950_alt_1970, glam_args)
                            __frontier_1950_alt_1970 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1950, 0), ))
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_use_dense_1981, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_ae2ad425f4194628bc81f4b58f2e3143(_frontier_1950, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_use_dense_1981, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, __frontier_1950_alt_1970, finch_size(_frontier_1950, 0))
                        end
                    end
                    __frontier_1950_in_dense_1972 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_7e160bd338b942e892292f8b7dd79da5(__frontier_1950_use_dense_1981, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, __frontier_1950_in_dense_1972)
                    __frontier_1950_use_dense_1981 = glam_release!(__frontier_1950_use_dense_1981, glam_args)
                else
                    _visited_use_dense_1968 = glam_release!(_visited_use_dense_1968, glam_args)
                    if __frontier_1950_in_dense_1972[]
                        __frontier_1950_in_dense_1972 = glam_release!(__frontier_1950_in_dense_1972, glam_args)
                        _visited_stored_2059 = glam_dimension_size(visited, 0)
                        __frontier_1950_alt_1970 = glam_release!(__frontier_1950_alt_1970, glam_args)
                        _frontier_stored_2044 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_2047 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2048 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2049 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _push_pull_condition_2049, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_fc12640ac4e243e59051d57c0bc7ee1b(visited, _visited_stored_2059, _G_T_2005, _frontier_stored_2044, __G_T_2043_stored_2045, G, _G_stored_2007, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2050_stored_2052, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, frontier, level, level_idx, _push_pull_cost_2047, _push_pull_cost_2048, _push_pull_condition_2049)
                        _frontier_stored_2044 = glam_release!(_frontier_stored_2044, glam_args)
                        _push_pull_cost_2047 = glam_release!(_push_pull_cost_2047, glam_args)
                        _push_pull_cost_2048 = glam_release!(_push_pull_cost_2048, glam_args)
                        _visited_stored_2059 = glam_release!(_visited_stored_2059, glam_args)
                        if _push_pull_condition_2049[]
                            _push_pull_condition_2049 = glam_release!(_push_pull_condition_2049, glam_args)
                            __frontier_1950_alt_1970 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2005, 0), ))
                            _short_circuit_4934 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_29804f8ec4bb41d992019bc27bdd26f3(frontier, _G_T_2005, visited, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, level, level_idx, __frontier_1950_alt_1970, _short_circuit_4934, finch_size(frontier, 0), finch_size(_G_T_2005, 0))
                            _short_circuit_4934 = glam_release!(_short_circuit_4934, glam_args)
                        else
                            _push_pull_condition_2049 = glam_release!(_push_pull_condition_2049, glam_args)
                            __frontier_1950_alt_1970 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_1b64592dd8974dbd87c1a00cd495762e(frontier, G, visited, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, level, level_idx, __frontier_1950_alt_1970, finch_size(frontier, 0), finch_size(G, 1))
                        end
                        __frontier_1950_nnz_1987 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_1950_use_dense_1985 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_1950_to_sparse_1986 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_to_sparse_1986, __frontier_1950_use_dense_1985, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_47a97263b78e46da990dc2feca0e604a(__frontier_1950_alt_1970, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, __frontier_1950_nnz_1987, __frontier_1950_use_dense_1985, __frontier_1950_to_sparse_1986, finch_size(__frontier_1950_alt_1970, 0))
                        __frontier_1950_nnz_1987 = glam_release!(__frontier_1950_nnz_1987, glam_args)
                        if __frontier_1950_to_sparse_1986[]
                            __frontier_1950_to_sparse_1986 = glam_release!(__frontier_1950_to_sparse_1986, glam_args)
                            _frontier_1950 = glam_release!(_frontier_1950, glam_args)
                            _frontier_1950 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_1950_alt_1970, 0), ))
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_use_dense_1985, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_05baa17cf85941569e9d2eb8cd55790b(__frontier_1950_alt_1970, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_use_dense_1985, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, _frontier_1950, finch_size(__frontier_1950_alt_1970, 0))
                        else
                            __frontier_1950_to_sparse_1986 = glam_release!(__frontier_1950_to_sparse_1986, glam_args)
                        end
                    else
                        __frontier_1950_in_dense_1972 = glam_release!(__frontier_1950_in_dense_1972, glam_args)
                        _visited_stored_2060 = glam_dimension_size(visited, 0)
                        _frontier_1950 = glam_release!(_frontier_1950, glam_args)
                        _frontier_stored_2051 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_2054 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2055 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2056 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _push_pull_condition_2056, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_ea4ec0e971334cfe96eb13ff036f78db(visited, _visited_stored_2060, _G_T_2005, _frontier_stored_2051, __G_T_2050_stored_2052, G, _G_stored_2007, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __frontier_1950_alt_1970, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, frontier, level, level_idx, _push_pull_cost_2054, _push_pull_cost_2055, _push_pull_condition_2056)
                        _frontier_stored_2051 = glam_release!(_frontier_stored_2051, glam_args)
                        _push_pull_cost_2054 = glam_release!(_push_pull_cost_2054, glam_args)
                        _push_pull_cost_2055 = glam_release!(_push_pull_cost_2055, glam_args)
                        _visited_stored_2060 = glam_release!(_visited_stored_2060, glam_args)
                        if _push_pull_condition_2056[]
                            _push_pull_condition_2056 = glam_release!(_push_pull_condition_2056, glam_args)
                            _frontier_1950 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_2005, 0), ))
                            _short_circuit_5223 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_22daacc488d540a4b587d48874c694b4(frontier, _G_T_2005, visited, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, level, level_idx, _frontier_1950, _short_circuit_5223, finch_size(frontier, 0), finch_size(_G_T_2005, 0))
                            _short_circuit_5223 = glam_release!(_short_circuit_5223, glam_args)
                        else
                            _push_pull_condition_2056 = glam_release!(_push_pull_condition_2056, glam_args)
                            _frontier_1950 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_882c24089fa542d78cf2fe9bc8b0c730(frontier, G, visited, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, level, level_idx, _frontier_1950, finch_size(frontier, 0), finch_size(G, 1))
                        end
                        __frontier_1950_stored_1988 = glam_dimension_size(_frontier_1950, 0)
                        __frontier_1950_use_dense_1985 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_use_dense_1985, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_58721e6a6dbb4598a8848166bd1cb314(__frontier_1950_stored_1988, _frontier_1950, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, __frontier_1950_use_dense_1985)
                        __frontier_1950_stored_1988 = glam_release!(__frontier_1950_stored_1988, glam_args)
                        if __frontier_1950_use_dense_1985[]
                            __frontier_1950_alt_1970 = glam_release!(__frontier_1950_alt_1970, glam_args)
                            __frontier_1950_alt_1970 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1950, 0), ))
                            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_use_dense_1985, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_ae2ad425f4194628bc81f4b58f2e3143(_frontier_1950, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_use_dense_1985, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, __frontier_1950_alt_1970, finch_size(_frontier_1950, 0))
                        end
                    end
                    __frontier_1950_in_dense_1972 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_7e160bd338b942e892292f8b7dd79da5(__frontier_1950_use_dense_1985, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, __frontier_1950_in_dense_1972)
                    __frontier_1950_use_dense_1985 = glam_release!(__frontier_1950_use_dense_1985, glam_args)
                end
            end
            if __frontier_1950_in_dense_1972[]
                if _frontier_in_dense_1958[]
                    _frontier_in_dense_1958 = glam_release!(_frontier_in_dense_1958, glam_args)
                    _frontier_alt_1956 = glam_release!(_frontier_alt_1956, glam_args)
                    _frontier_alt_1956 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_1950_alt_1970, 0), ))
                    _frontier_nnz_1961 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_1959 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _frontier_to_sparse_1960 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_to_sparse_1960, _frontier_use_dense_1959, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_4b87110e745249559f99571a3af785fb(__frontier_1950_alt_1970, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, _frontier_alt_1956, _frontier_nnz_1961, _frontier_use_dense_1959, _frontier_to_sparse_1960, finch_size(__frontier_1950_alt_1970, 0))
                    _frontier_nnz_1961 = glam_release!(_frontier_nnz_1961, glam_args)
                    if _frontier_to_sparse_1960[]
                        _frontier_to_sparse_1960 = glam_release!(_frontier_to_sparse_1960, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_1950_alt_1970, 0), ))
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_use_dense_1959, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_40043de660754026874590acf13cc4e1(__frontier_1950_alt_1970, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_use_dense_1959, _visited_alt_1963, _visited_in_dense_1965, G, level, level_idx, visited, frontier, finch_size(__frontier_1950_alt_1970, 0))
                    else
                        _frontier_to_sparse_1960 = glam_release!(_frontier_to_sparse_1960, glam_args)
                    end
                else
                    _frontier_in_dense_1958 = glam_release!(_frontier_in_dense_1958, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_1950_alt_1970, 0), ))
                    (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_20060e571e51443ca3877f9a72a9d511(__frontier_1950_alt_1970, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _visited_alt_1963, _visited_in_dense_1965, G, level, level_idx, visited, frontier, finch_size(__frontier_1950_alt_1970, 0))
                    _frontier_stored_1962 = glam_dimension_size(frontier, 0)
                    _frontier_use_dense_1959 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_use_dense_1959, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_1e48519637a54b4fa04ef42860957f36(_frontier_stored_1962, frontier, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _visited_alt_1963, _visited_in_dense_1965, G, level, level_idx, visited, _frontier_use_dense_1959)
                    _frontier_stored_1962 = glam_release!(_frontier_stored_1962, glam_args)
                    if _frontier_use_dense_1959[]
                        _frontier_alt_1956 = glam_release!(_frontier_alt_1956, glam_args)
                        _frontier_alt_1956 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), ))
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_use_dense_1959, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_7126e1c9a9604c97a8c1fdc6d3a9fa0e(frontier, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_use_dense_1959, _visited_alt_1963, _visited_in_dense_1965, G, level, level_idx, visited, _frontier_alt_1956, finch_size(frontier, 0))
                    end
                end
            else
                if _frontier_in_dense_1958[]
                    _frontier_in_dense_1958 = glam_release!(_frontier_in_dense_1958, glam_args)
                    _frontier_alt_1956 = glam_release!(_frontier_alt_1956, glam_args)
                    _frontier_alt_1956 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1950, 0), ))
                    _frontier_nnz_1961 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_1959 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _frontier_to_sparse_1960 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_to_sparse_1960, _frontier_use_dense_1959, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_6f0e989097834b63a3ba183df51c67cb(_frontier_1950, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, _frontier_alt_1956, _frontier_nnz_1961, _frontier_use_dense_1959, _frontier_to_sparse_1960, finch_size(_frontier_1950, 0), finch_size(_frontier_alt_1956, 0))
                    _frontier_nnz_1961 = glam_release!(_frontier_nnz_1961, glam_args)
                    if _frontier_to_sparse_1960[]
                        _frontier_to_sparse_1960 = glam_release!(_frontier_to_sparse_1960, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_alt_1956, 0), ))
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_use_dense_1959, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_c91a694919b44cff8f7e4a23756d7b48(_frontier_alt_1956, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_use_dense_1959, _visited_alt_1963, _visited_in_dense_1965, G, level, level_idx, visited, frontier, finch_size(_frontier_alt_1956, 0))
                    else
                        _frontier_to_sparse_1960 = glam_release!(_frontier_to_sparse_1960, glam_args)
                    end
                else
                    _frontier_in_dense_1958 = glam_release!(_frontier_in_dense_1958, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_1950, 0), ))
                    (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_daa98729723c4b03a9660237ce6d69eb(_frontier_1950, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_alt_1956, _visited_alt_1963, _visited_in_dense_1965, G, level, level_idx, visited, frontier, finch_size(_frontier_1950, 0))
                    _frontier_stored_1962 = glam_dimension_size(frontier, 0)
                    _frontier_use_dense_1959 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_use_dense_1959, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_1e48519637a54b4fa04ef42860957f36(_frontier_stored_1962, frontier, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _visited_alt_1963, _visited_in_dense_1965, G, level, level_idx, visited, _frontier_use_dense_1959)
                    _frontier_stored_1962 = glam_release!(_frontier_stored_1962, glam_args)
                    if _frontier_use_dense_1959[]
                        _frontier_alt_1956 = glam_release!(_frontier_alt_1956, glam_args)
                        _frontier_alt_1956 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1950, 0), ))
                        (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_use_dense_1959, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_9175213bc1704f67894747f49c091e55(_frontier_1950, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_use_dense_1959, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, _frontier_alt_1956, finch_size(_frontier_1950, 0))
                    end
                end
            end
            _frontier_in_dense_1958 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _frontier_use_dense_1959, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, ) = kernel_4e52a4e1bff4410daeddc5e6f09e2e94(_frontier_use_dense_1959, level_idx, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, visited, _frontier_in_dense_1958)
            if _frontier_use_dense_1959[]
                _frontier_use_dense_1959 = glam_release!(_frontier_use_dense_1959, glam_args)
                nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, nonempty, visited, ) = kernel_e93aa7d1cda74cfa9e3f2b2ebd2cb7ed(_frontier_alt_1956, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, visited, nonempty, finch_size(_frontier_alt_1956, 0))
            else
                _frontier_use_dense_1959 = glam_release!(_frontier_use_dense_1959, glam_args)
                nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, frontier, level, level_idx, nonempty, visited, ) = kernel_968fc9f6162e46a6917d78e1ed8a6341(frontier, __G_T_2005_stored_2006, __G_T_2011_stored_2012, __G_T_2017_stored_2018, __G_T_2023_stored_2024, __G_T_2029_stored_2031, __G_T_2036_stored_2038, __G_T_2043_stored_2045, __G_T_2050_stored_2052, __frontier_1950_alt_1970, __frontier_1950_in_dense_1972, _G_T_2005, _G_stored_2007, _frontier_1950, _frontier_alt_1956, _frontier_in_dense_1958, _visited_alt_1963, _visited_in_dense_1965, G, level, level_idx, visited, nonempty, finch_size(frontier, 0))
            end
        end
        nonempty = glam_release!(nonempty, glam_args)
        break
    end
    nonempty = glam_release!(nonempty, glam_args)
    __frontier_1950_alt_1970 = glam_release!(__frontier_1950_alt_1970, glam_args)
    _frontier_1950 = glam_release!(_frontier_1950, glam_args)
    _frontier_alt_1956 = glam_release!(_frontier_alt_1956, glam_args)
    _visited_alt_1963 = glam_release!(_visited_alt_1963, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    visited = glam_release!(visited, glam_args)
    if _frontier_in_dense_1958[]
        _frontier_in_dense_1958 = glam_release!(_frontier_in_dense_1958, glam_args)
    else
        _frontier_in_dense_1958 = glam_release!(_frontier_in_dense_1958, glam_args)
    end
    if _visited_in_dense_1965[]
        _visited_in_dense_1965 = glam_release!(_visited_in_dense_1965, glam_args)
    else
        _visited_in_dense_1965 = glam_release!(_visited_in_dense_1965, glam_args)
    end
    if __frontier_1950_in_dense_1972[]
        __frontier_1950_in_dense_1972 = glam_release!(__frontier_1950_in_dense_1972, glam_args)
    else
        __frontier_1950_in_dense_1972 = glam_release!(__frontier_1950_in_dense_1972, glam_args)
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
