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
    Finch.@finch_kernel function kernel_6d6760c9a87546118e38a8a24088d9b6(v0,v1,v2)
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
    Finch.@finch_kernel function kernel_4da6a7bf6b2c45768ebe5800577e1254(v0,v1,v2,v3)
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
    Finch.@finch_kernel function kernel_f00609b7f67c4f10abb05f9c93ebd3e1(v0,v1,v2,v3)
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
        v7 = 1
    Finch.@finch_kernel function kernel_02f5ddc786154a8f831553537394f5c0(v0,v1,v2,v3,v4,v5,v6,v7)
        v4[] := 1
        v5 .= false
        for v12 = 1:v7
            v5[] |= v0[v12]
        end
        v6[] := finch_size(v0,0)
        return v6,v1,v0,v2,v4,v5,v3
    end
end)

# block kernel 4
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #init_arg#1958 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#1951, #init_arg#1958, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_126b6a0e67f94d109fb7c690e7880b66(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := finch_size(v0,0)
        return v1,v7,v2,v0,v3,v4,v5,v6
    end
end)

# block kernel 5
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#1965 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #init_arg#1965, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_05d836a71a4642229cb5fa7e67d6178e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := false
        v9[] := finch_size(v0,0)
        return v1,v2,v8,v9,v3,v4,v5,v6,v7,v0
    end
end)

# block kernel 6
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#1972 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#1957, #frontier_in_dense#1959, #init_arg#1972, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_b3e471a942d04926b7e449c2e391ab24(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := false
        v11[] := finch_size(v0,0)
        return v1,v2,v11,v3,v10,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 7
# arguments: ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_2203bf4a424a4b2c85d5e6fab749a405(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := false
        return v0,v11,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 8
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_08f7a95907ba4050a4d6dc52bce419ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v21)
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
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_d721a335755b4084aa941021ce415492(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        for v33 = 1:v23
            v0[v33] |= (v1[v33] * v2[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v16,v17,v18,v19,v20,v0,v2,v21
    end
end)

# block kernel 10
# arguments: #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_use_dense#1967 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_use_dense#1967, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_dbd4c7d6d50642908ac96f3c81038235(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        for v33 = 1:v23
            v0[v33] |= v1[v33]
        end
        v21[] := true
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v0,v21,v16,v17,v18,v19,v20
    end
end)

# block kernel 11
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_8d597a0981334d759bd5f4f5e5b0c52e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        for v32 = 1:v22
            if !isequal(v1[v32],false)
                v0[v32] |= v1[v32]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18,v19,v20,v0
    end
end)

# block kernel 12
# arguments: #visited_stored#1968 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#1967 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_use_dense#1967, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_042458bccec741b58784a34dc1245934(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v22,v18,v19,v20,v21,v1
    end
end)

# block kernel 13
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_use_dense#1967 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_use_dense#1967, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_c787fa556248452f9eab8ae96a985610(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            v21[v33] <<Finch.initwrite(false)>>= v0[v33]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v16,v17,v18,v19,v20,v0
    end
end)

# block kernel 14
# arguments: #visited_use_dense#1967 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, #visited_use_dense#1967, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_c902d539b0a84d79a0ebefecef12f799(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22,v0,v17,v18,v19,v20,v21
    end
end)

# block kernel 15
# arguments: #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#1993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#1994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#1995 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #push_pull_condition#1995, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_e145ce3f953f49f5ab03d61f96245784(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1))
        v21[] := (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v22[] := (v20[] <= v21[])
        return v3,v6,v7,v8,v9,v10,v11,v12,v0,v5,v13,v2,v14,v22,v1,v15,v4,v16,v17,v18,v19
    end
end)

# block kernel 16
# arguments: #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#2812 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_407067e4d02340c4a566c39223aed373(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_ab0823f9c7dc4a8db9d8e7f7d3de2636(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_nnz#1976 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1951_use_dense#1974 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#1951_to_sparse#1975 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_to_sparse#1975, ##frontier#1951_use_dense#1974, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_680c49c5c9c940e5bd54f2eacbdb7cab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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
# arguments: ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#1974 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_use_dense#1974, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_d4d4c138f7304d289b9b112343da8595(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#1999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2001 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier_alt#1957, #frontier_in_dense#1959, #push_pull_condition#2001, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_cf62f8a1dce547c8babf171e13f8fcdc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1))
        v21[] := (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v22[] := (v20[] <= v21[])
        return v6,v3,v7,v8,v9,v10,v11,v12,v13,v0,v5,v2,v14,v22,v1,v15,v4,v16,v17,v18,v19
    end
end)

# block kernel 21
# arguments: #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#3041 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_a4d7263032474055af256e640addeca8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_83b08eefa4954a09a72b2bbe19507f8c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#1951_stored#1977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_use_dense#1974 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_use_dense#1974, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_fe64c975d6114db39410b61879673177(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v22,v11,v12,v1,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 24
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#1974 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_use_dense#1974, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_1203db65439d4b30b1523edcee242dfc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            v21[v33] <<Finch.initwrite(false)>>= v0[v33]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v21,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 25
# arguments: ##frontier#1951_use_dense#1974 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_044d2dbfefdd463b92b1b7e098e0278e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v22,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 26
# arguments: #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_stored#2003 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2008 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #push_pull_condition#2008, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_28a86f4b1c074686ad90e379da59b146(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21[] := (max(min(finch_size(v0,0),v1[]),1) * max(min(finch_size(v2,0),v3[]),1))
        v22[] := (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v23[] := (v21[] <= v22[])
        return v6,v7,v3,v8,v9,v10,v11,v12,v0,v5,v13,v2,v14,v23,v15,v16,v4,v17,v18,v19,v20
    end
end)

# block kernel 27
# arguments: #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#3382 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_13ac1c913ef84743b6412474b004b620(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_d687c30d62614cb0a5b976ba62237550(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_nnz#1980 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1951_use_dense#1978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#1951_to_sparse#1979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_to_sparse#1979, ##frontier#1951_use_dense#1978, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
# reuses kernel_680c49c5c9c940e5bd54f2eacbdb7cab

# block kernel 30
# arguments: ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#1978 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_use_dense#1978, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
# reuses kernel_d4d4c138f7304d289b9b112343da8595

# block kernel 31
# arguments: #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_stored#2010 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2015 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier_alt#1957, #frontier_in_dense#1959, #push_pull_condition#2015, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_41f91a933f8a4e798f09f4e207a3e56f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21[] := (max(min(finch_size(v0,0),v1[]),1) * max(min(finch_size(v2,0),v3[]),1))
        v22[] := (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v23[] := (v21[] <= v22[])
        return v6,v7,v8,v3,v9,v10,v11,v12,v13,v0,v5,v2,v14,v23,v15,v16,v4,v17,v18,v19,v20
    end
end)

# block kernel 32
# arguments: #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#3669 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_2bae63e9b3a14765ba47386b18f538a9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_ea5b329ff68e4da4b0e65034b1918121(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#1951_stored#1981 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_use_dense#1978 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_use_dense#1978, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
# reuses kernel_fe64c975d6114db39410b61879673177

# block kernel 35
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#1978 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_use_dense#1978, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
# reuses kernel_1203db65439d4b30b1523edcee242dfc

# block kernel 36
# arguments: ##frontier#1951_use_dense#1978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
# reuses kernel_044d2dbfefdd463b92b1b7e098e0278e

# block kernel 37
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_37c54c19127a445ca7f5548202f70fe9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        for v33 = 1:v23
            v0[v33] |= (v1[v33] * v2[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v1,v0,v2,v21
    end
end)

# block kernel 38
# arguments: #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_use_dense#1969 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_use_dense#1969, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_10f454e00dd34ee9943b33b26fe4611c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        for v33 = 1:v23
            v0[v33] |= v1[v33]
        end
        v21[] := true
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0,v21,v17,v1,v18,v19,v20
    end
end)

# block kernel 39
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_259f71b84dfc4b1b81c09eb7a1953624(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        for v32 = 1:v22
            if !isequal(v1[v32],false)
                v0[v32] |= v1[v32]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v1,v19,v20,v0
    end
end)

# block kernel 40
# arguments: #visited_stored#1970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#1969 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_use_dense#1969, G, frontier, level, level_idx, visited
# reuses kernel_042458bccec741b58784a34dc1245934

# block kernel 41
# arguments: visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_use_dense#1969 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_use_dense#1969, G, frontier, level, level_idx, visited
# reuses kernel_c787fa556248452f9eab8ae96a985610

# block kernel 42
# arguments: #visited_use_dense#1969 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, #visited_use_dense#1969, G, frontier, level, level_idx, visited
# reuses kernel_c902d539b0a84d79a0ebefecef12f799

# block kernel 43
# arguments: #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#2017 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2021 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2022 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #push_pull_condition#2022, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_89077166dd264326bf1d9c36d4d4aac7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v22[] := (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v23[] := (v21[] <= v22[])
        return v6,v7,v8,v9,v3,v10,v11,v12,v0,v5,v13,v14,v15,v23,v1,v16,v4,v17,v18,v19,v20
    end
end)

# block kernel 44
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#4290 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_0dff2c43ab1641cab57f52919701c52a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_c5825426d4cb4e7ab948c90204146c2c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_nnz#1984 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1951_use_dense#1982 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#1951_to_sparse#1983 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_to_sparse#1983, ##frontier#1951_use_dense#1982, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
# reuses kernel_680c49c5c9c940e5bd54f2eacbdb7cab

# block kernel 47
# arguments: ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#1982 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_use_dense#1982, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
# reuses kernel_d4d4c138f7304d289b9b112343da8595

# block kernel 48
# arguments: #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#2024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2027 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2029 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier_alt#1957, #frontier_in_dense#1959, #push_pull_condition#2029, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_01a9e56f24994176a38bef6b6b6cdf85(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v22[] := (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v23[] := (v21[] <= v22[])
        return v6,v7,v8,v9,v10,v3,v11,v12,v13,v0,v5,v14,v15,v23,v1,v16,v4,v17,v18,v19,v20
    end
end)

# block kernel 49
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#4577 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_d7f5af7dcb144bbfafa48cc0d5423aec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_428cd1bc36054490b5ac06106e3da934(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#1951_stored#1985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_use_dense#1982 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_use_dense#1982, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
# reuses kernel_fe64c975d6114db39410b61879673177

# block kernel 52
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#1982 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_use_dense#1982, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
# reuses kernel_1203db65439d4b30b1523edcee242dfc

# block kernel 53
# arguments: ##frontier#1951_use_dense#1982 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
# reuses kernel_044d2dbfefdd463b92b1b7e098e0278e

# block kernel 54
# arguments: #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_stored#2031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#2032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2035 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2037 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #push_pull_condition#2037, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_75d9571554de44a2958e72a630268d18(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22[] := (max(min(finch_size(v0,0),v1[]),1) * max(min(v2[],v3[]),1))
        v23[] := (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v24[] := (v22[] <= v23[])
        return v6,v7,v8,v9,v10,v11,v3,v12,v0,v5,v13,v14,v15,v24,v16,v17,v4,v18,v19,v20,v21
    end
end)

# block kernel 55
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #short_circuit#4920 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_41d3fd0f2bf245de852c76d5433d17f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_162161a7a12d42d986b49ef01c612ad8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_nnz#1988 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#1951_use_dense#1986 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#1951_to_sparse#1987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_to_sparse#1987, ##frontier#1951_use_dense#1986, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
# reuses kernel_680c49c5c9c940e5bd54f2eacbdb7cab

# block kernel 58
# arguments: ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#1986 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_use_dense#1986, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
# reuses kernel_d4d4c138f7304d289b9b112343da8595

# block kernel 59
# arguments: #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_stored#2039 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#2040 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2043 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2044 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2045 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier_alt#1957, #frontier_in_dense#1959, #push_pull_condition#2045, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4cdccce240a34c7387e255875a05def3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22[] := (max(min(finch_size(v0,0),v1[]),1) * max(min(v2[],v3[]),1))
        v23[] := (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v24[] := (v22[] <= v23[])
        return v6,v7,v8,v9,v10,v11,v12,v3,v13,v0,v5,v14,v15,v24,v16,v17,v4,v18,v19,v20,v21
    end
end)

# block kernel 60
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#5209 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_5ee0206bb30540898c54306eaf5aa71e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_f0e0fcff7ddf4550acd6bd00c74e1ca2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#1951_stored#1989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_use_dense#1986 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_use_dense#1986, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
# reuses kernel_fe64c975d6114db39410b61879673177

# block kernel 63
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_use_dense#1986 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_use_dense#1986, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
# reuses kernel_1203db65439d4b30b1523edcee242dfc

# block kernel 64
# arguments: ##frontier#1951_use_dense#1986 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
# reuses kernel_044d2dbfefdd463b92b1b7e098e0278e

# block kernel 65
# arguments: ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#1962 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#1960 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#1961 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_to_sparse#1961, #frontier_use_dense#1960, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_a9fe4c29aa0941a3a4a934b2ea0ca3cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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
# arguments: ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#1960 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_use_dense#1960, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_aff56291fede44da9dd90fa6c3a7c601(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_7e5ee8b5b93a4dd2977e72e36caa7fef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #frontier_stored#1963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#1960 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_use_dense#1960, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_a3c35bfde88e4b46b07633308d5e7da4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22,v16,v17,v18,v1,v19,v20,v21
    end
end)

# block kernel 69
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#1960 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_use_dense#1960, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_d63b921cf9284a40900df927d99165e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            v21[v33] <<Finch.initwrite(false)>>= v0[v33]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v21,v14,v15,v16,v17,v0,v18,v19,v20
    end
end)

# block kernel 70
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#1962 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#1960 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#1961 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_to_sparse#1961, #frontier_use_dense#1960, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_64dbcc2e800949049fe794171b758b52(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v34)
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
# arguments: #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#1960 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_use_dense#1960, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_bae0e2f7f3ce4509b98fd2ca6999303a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_18fc6719afef433397c947b35bc13ba7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #frontier_stored#1963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#1960 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_use_dense#1960, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
# reuses kernel_a3c35bfde88e4b46b07633308d5e7da4

# block kernel 74
# arguments: #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#1960 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_use_dense#1960, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_4bdc0f9b55de4933b0c39bcf3e4570bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            v21[v33] <<Finch.initwrite(false)>>= v0[v33]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 75
# arguments: #frontier_use_dense#1960 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #frontier_use_dense#1960, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, visited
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
    Finch.@finch_kernel function kernel_0309417011a44d268d8adc8f3293aa72(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22,v0,v16,v17,v18,v19,v20,v1,v21
    end
end)

# block kernel 76
# arguments: #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_40b16ada0d77461d913f889da086028f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22 .= false
        for v34 = 1:v23
            v22[] |= v0[v34]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v18,v19,v20,v22,v21
    end
end)

# block kernel 77
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1990_stored#1991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#1996_stored#1997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2002_stored#2004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2009_stored#2011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2016_stored#2018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2023_stored#2025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2030_stored#2033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2038_stored#2041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#1951_alt#1971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#1951_in_dense#1973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#1990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#1951 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1957 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1959 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#1964 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #visited_in_dense#1966 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1990_stored#1991, ##G_T#1996_stored#1997, ##G_T#2002_stored#2004, ##G_T#2009_stored#2011, ##G_T#2016_stored#2018, ##G_T#2023_stored#2025, ##G_T#2030_stored#2033, ##G_T#2038_stored#2041, ##frontier#1951_alt#1971, ##frontier#1951_in_dense#1973, #G_T#1990, #G_stored#1992, #frontier#1951, #frontier_alt#1957, #frontier_in_dense#1959, #visited_alt#1964, #visited_in_dense#1966, G, frontier, level, level_idx, nonempty, visited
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
    Finch.@finch_kernel function kernel_57fb3eaa92af43449d70083affd3ce2f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
    local _init_arg_1952, frontier, _init_arg_1953, level, _init_arg_1954, visited, level_idx, nonempty, _init_arg_1955, _frontier_1951, _init_arg_1958, _frontier_alt_1957, _frontier_in_dense_1959, _init_arg_1965, _visited_alt_1964, _visited_in_dense_1966, _init_arg_1972, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _visited_use_dense_1967, _visited_stored_1968, _push_pull_cost_1993, _push_pull_cost_1994, _push_pull_condition_1995, _short_circuit_2812, __frontier_1951_nnz_1976, __frontier_1951_use_dense_1974, __frontier_1951_to_sparse_1975, _push_pull_cost_1999, _push_pull_cost_2000, _push_pull_condition_2001, _short_circuit_3041, __frontier_1951_stored_1977, _visited_stored_2003, _push_pull_cost_2006, _push_pull_cost_2007, _push_pull_condition_2008, _short_circuit_3382, __frontier_1951_nnz_1980, __frontier_1951_use_dense_1978, __frontier_1951_to_sparse_1979, _visited_stored_2010, _push_pull_cost_2013, _push_pull_cost_2014, _push_pull_condition_2015, _short_circuit_3669, __frontier_1951_stored_1981, _visited_use_dense_1969, _visited_stored_1970, _frontier_stored_2017, _push_pull_cost_2020, _push_pull_cost_2021, _push_pull_condition_2022, _short_circuit_4290, __frontier_1951_nnz_1984, __frontier_1951_use_dense_1982, __frontier_1951_to_sparse_1983, _frontier_stored_2024, _push_pull_cost_2027, _push_pull_cost_2028, _push_pull_condition_2029, _short_circuit_4577, __frontier_1951_stored_1985, _visited_stored_2031, _frontier_stored_2032, _push_pull_cost_2035, _push_pull_cost_2036, _push_pull_condition_2037, _short_circuit_4920, __frontier_1951_nnz_1988, __frontier_1951_use_dense_1986, __frontier_1951_to_sparse_1987, _visited_stored_2039, _frontier_stored_2040, _push_pull_cost_2043, _push_pull_cost_2044, _push_pull_condition_2045, _short_circuit_5209, __frontier_1951_stored_1989, _frontier_nnz_1962, _frontier_use_dense_1960, _frontier_to_sparse_1961, _frontier_stored_1963
    glam_args = (G, source, )
    _init_arg_1952 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1952, G, source, ) = kernel_6d6760c9a87546118e38a8a24088d9b6(G, source, _init_arg_1952)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1952[]))), Int(_init_arg_1952[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1952[])), Finch.PlusOneVector(Int64[])))
    _init_arg_1952 = glam_release!(_init_arg_1952, glam_args)
    _init_arg_1953 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1953, G, frontier, ) = kernel_4da6a7bf6b2c45768ebe5800577e1254(frontier, source, G, _init_arg_1953)
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_1953[]))), Int(_init_arg_1953[])))
    _init_arg_1953 = glam_release!(_init_arg_1953, glam_args)
    _init_arg_1954 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1954, G, frontier, level, ) = kernel_f00609b7f67c4f10abb05f9c93ebd3e1(G, frontier, level, _init_arg_1954)
    visited = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1954[]))), Int(_init_arg_1954[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1954[])), Finch.PlusOneVector(Int64[])))
    _init_arg_1954 = glam_release!(_init_arg_1954, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_1955 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1955, G, frontier, level, level_idx, nonempty, visited, ) = kernel_02f5ddc786154a8f831553537394f5c0(frontier, G, level, visited, level_idx, nonempty, _init_arg_1955, finch_size(frontier, 0))
    _frontier_1951 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1955[]))), Int(_init_arg_1955[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1955[])), Finch.PlusOneVector(Int64[])))
    _init_arg_1955 = glam_release!(_init_arg_1955, glam_args)
    _init_arg_1958 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_1951, _init_arg_1958, G, frontier, level, level_idx, nonempty, visited, ) = kernel_126b6a0e67f94d109fb7c690e7880b66(frontier, _frontier_1951, G, level, level_idx, nonempty, visited, _init_arg_1958)
    _frontier_alt_1957 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1958[]))), Int(_init_arg_1958[])))
    _init_arg_1958 = glam_release!(_init_arg_1958, glam_args)
    _frontier_in_dense_1959 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_1965 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _init_arg_1965, G, frontier, level, level_idx, nonempty, visited, ) = kernel_05d836a71a4642229cb5fa7e67d6178e(visited, _frontier_1951, _frontier_alt_1957, G, frontier, level, level_idx, nonempty, _frontier_in_dense_1959, _init_arg_1965)
    _visited_alt_1964 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1965[]))), Int(_init_arg_1965[])))
    _init_arg_1965 = glam_release!(_init_arg_1965, glam_args)
    _visited_in_dense_1966 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_1972 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_alt_1957, _frontier_in_dense_1959, _init_arg_1972, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, nonempty, visited, ) = kernel_b3e471a942d04926b7e449c2e391ab24(_frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, G, frontier, level, level_idx, nonempty, visited, _visited_in_dense_1966, _init_arg_1972)
    _frontier_1951 = glam_release!(_frontier_1951, glam_args)
    __frontier_1951_alt_1971 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1972[]))), Int(_init_arg_1972[])))
    _init_arg_1972 = glam_release!(_init_arg_1972, glam_args)
    __frontier_1951_in_dense_1973 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, nonempty, visited, ) = kernel_2203bf4a424a4b2c85d5e6fab749a405(__frontier_1951_alt_1971, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, nonempty, visited, __frontier_1951_in_dense_1973)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        _frontier_1951 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(level, 0), ))
        nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, nonempty, visited, ) = kernel_08f7a95907ba4050a4d6dc52bce419ca(level, frontier, level_idx, visited, G, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, _frontier_1951, nonempty, finch_size(frontier, 0), finch_size(G, 1), finch_size(_frontier_1951, 0))
        _G_T_1990 = glam_transpose(G, (1, 0,))
        _G_stored_1992 = glam_dimension_size(G, 1)
        __G_T_1990_stored_1991 = glam_dimension_size(_G_T_1990, 1)
        __G_T_1996_stored_1997 = glam_dimension_size(_G_T_1990, 1)
        __G_T_2002_stored_2004 = glam_dimension_size(_G_T_1990, 1)
        __G_T_2009_stored_2011 = glam_dimension_size(_G_T_1990, 1)
        __G_T_2016_stored_2018 = glam_dimension_size(_G_T_1990, 1)
        __G_T_2023_stored_2025 = glam_dimension_size(_G_T_1990, 1)
        __G_T_2030_stored_2033 = glam_dimension_size(_G_T_1990, 1)
        __G_T_2038_stored_2041 = glam_dimension_size(_G_T_1990, 1)
        while nonempty[]
            nonempty = glam_release!(nonempty, glam_args)
            if _frontier_in_dense_1959[]
                (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_d721a335755b4084aa941021ce415492(level, _frontier_alt_1957, level_idx, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, visited, finch_size(_frontier_alt_1957, 0))
                if _visited_in_dense_1966[]
                    _visited_in_dense_1966 = glam_release!(_visited_in_dense_1966, glam_args)
                    _visited_use_dense_1967 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_use_dense_1967, G, frontier, level, level_idx, visited, ) = kernel_dbd4c7d6d50642908ac96f3c81038235(_visited_alt_1964, _frontier_alt_1957, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_in_dense_1959, G, frontier, level, level_idx, visited, _visited_use_dense_1967, finch_size(_frontier_alt_1957, 0))
                else
                    _visited_in_dense_1966 = glam_release!(_visited_in_dense_1966, glam_args)
                    (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, G, frontier, level, level_idx, visited, ) = kernel_8d597a0981334d759bd5f4f5e5b0c52e(visited, _frontier_alt_1957, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_in_dense_1959, _visited_alt_1964, G, frontier, level, level_idx, finch_size(_frontier_alt_1957, 0))
                    _visited_stored_1968 = glam_dimension_size(visited, 0)
                    _visited_use_dense_1967 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_use_dense_1967, G, frontier, level, level_idx, visited, ) = kernel_042458bccec741b58784a34dc1245934(_visited_stored_1968, visited, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, G, frontier, level, level_idx, _visited_use_dense_1967)
                    _visited_stored_1968 = glam_release!(_visited_stored_1968, glam_args)
                    if _visited_use_dense_1967[]
                        _visited_alt_1964 = glam_release!(_visited_alt_1964, glam_args)
                        _visited_alt_1964 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), ))
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_use_dense_1967, G, frontier, level, level_idx, visited, ) = kernel_c787fa556248452f9eab8ae96a985610(visited, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_use_dense_1967, G, frontier, level, level_idx, _visited_alt_1964, finch_size(visited, 0))
                    end
                end
                _visited_in_dense_1966 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, _visited_use_dense_1967, G, frontier, level, level_idx, visited, ) = kernel_c902d539b0a84d79a0ebefecef12f799(_visited_use_dense_1967, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, G, frontier, level, level_idx, visited, _visited_in_dense_1966)
                if _visited_use_dense_1967[]
                    _visited_use_dense_1967 = glam_release!(_visited_use_dense_1967, glam_args)
                    if __frontier_1951_in_dense_1973[]
                        __frontier_1951_in_dense_1973 = glam_release!(__frontier_1951_in_dense_1973, glam_args)
                        _push_pull_cost_1993 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_1994 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_1995 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _push_pull_condition_1995, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_e145ce3f953f49f5ab03d61f96245784(_G_T_1990, _visited_alt_1964, _frontier_alt_1957, __G_T_1990_stored_1991, G, _G_stored_1992, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _frontier_1951, _frontier_in_dense_1959, _visited_in_dense_1966, frontier, level, level_idx, visited, _push_pull_cost_1993, _push_pull_cost_1994, _push_pull_condition_1995)
                        __frontier_1951_alt_1971 = glam_release!(__frontier_1951_alt_1971, glam_args)
                        _push_pull_cost_1993 = glam_release!(_push_pull_cost_1993, glam_args)
                        _push_pull_cost_1994 = glam_release!(_push_pull_cost_1994, glam_args)
                        if _push_pull_condition_1995[]
                            _push_pull_condition_1995 = glam_release!(_push_pull_condition_1995, glam_args)
                            __frontier_1951_alt_1971 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_1990, 0), ))
                            _short_circuit_2812 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_407067e4d02340c4a566c39223aed373(_frontier_alt_1957, _G_T_1990, _visited_alt_1964, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _G_stored_1992, _frontier_1951, _frontier_in_dense_1959, _visited_in_dense_1966, G, frontier, level, level_idx, visited, __frontier_1951_alt_1971, _short_circuit_2812, finch_size(_frontier_alt_1957, 0), finch_size(_G_T_1990, 0))
                            _short_circuit_2812 = glam_release!(_short_circuit_2812, glam_args)
                        else
                            _push_pull_condition_1995 = glam_release!(_push_pull_condition_1995, glam_args)
                            __frontier_1951_alt_1971 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_ab0823f9c7dc4a8db9d8e7f7d3de2636(_frontier_alt_1957, G, _visited_alt_1964, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_in_dense_1959, _visited_in_dense_1966, frontier, level, level_idx, visited, __frontier_1951_alt_1971, finch_size(_frontier_alt_1957, 0), finch_size(G, 1))
                        end
                        __frontier_1951_nnz_1976 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_1951_use_dense_1974 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_1951_to_sparse_1975 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_to_sparse_1975, __frontier_1951_use_dense_1974, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_680c49c5c9c940e5bd54f2eacbdb7cab(__frontier_1951_alt_1971, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, __frontier_1951_nnz_1976, __frontier_1951_use_dense_1974, __frontier_1951_to_sparse_1975, finch_size(__frontier_1951_alt_1971, 0))
                        __frontier_1951_nnz_1976 = glam_release!(__frontier_1951_nnz_1976, glam_args)
                        if __frontier_1951_to_sparse_1975[]
                            __frontier_1951_to_sparse_1975 = glam_release!(__frontier_1951_to_sparse_1975, glam_args)
                            _frontier_1951 = glam_release!(_frontier_1951, glam_args)
                            _frontier_1951 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_1951_alt_1971, 0), ))
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_use_dense_1974, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_d4d4c138f7304d289b9b112343da8595(__frontier_1951_alt_1971, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_use_dense_1974, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, _frontier_1951, finch_size(__frontier_1951_alt_1971, 0))
                        else
                            __frontier_1951_to_sparse_1975 = glam_release!(__frontier_1951_to_sparse_1975, glam_args)
                        end
                    else
                        __frontier_1951_in_dense_1973 = glam_release!(__frontier_1951_in_dense_1973, glam_args)
                        _push_pull_cost_1999 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2000 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2001 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _push_pull_condition_2001, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_cf62f8a1dce547c8babf171e13f8fcdc(_G_T_1990, _visited_alt_1964, _frontier_alt_1957, __G_T_1996_stored_1997, G, _G_stored_1992, __G_T_1990_stored_1991, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _frontier_in_dense_1959, _visited_in_dense_1966, frontier, level, level_idx, visited, _push_pull_cost_1999, _push_pull_cost_2000, _push_pull_condition_2001)
                        _frontier_1951 = glam_release!(_frontier_1951, glam_args)
                        _push_pull_cost_1999 = glam_release!(_push_pull_cost_1999, glam_args)
                        _push_pull_cost_2000 = glam_release!(_push_pull_cost_2000, glam_args)
                        if _push_pull_condition_2001[]
                            _push_pull_condition_2001 = glam_release!(_push_pull_condition_2001, glam_args)
                            _frontier_1951 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_1990, 0), ))
                            _short_circuit_3041 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_a4d7263032474055af256e640addeca8(_frontier_alt_1957, _G_T_1990, _visited_alt_1964, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_stored_1992, _frontier_in_dense_1959, _visited_in_dense_1966, G, frontier, level, level_idx, visited, _frontier_1951, _short_circuit_3041, finch_size(_frontier_alt_1957, 0), finch_size(_G_T_1990, 0))
                            _short_circuit_3041 = glam_release!(_short_circuit_3041, glam_args)
                        else
                            _push_pull_condition_2001 = glam_release!(_push_pull_condition_2001, glam_args)
                            _frontier_1951 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_83b08eefa4954a09a72b2bbe19507f8c(_frontier_alt_1957, G, _visited_alt_1964, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_in_dense_1959, _visited_in_dense_1966, frontier, level, level_idx, visited, _frontier_1951, finch_size(_frontier_alt_1957, 0), finch_size(G, 1))
                        end
                        __frontier_1951_stored_1977 = glam_dimension_size(_frontier_1951, 0)
                        __frontier_1951_use_dense_1974 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_use_dense_1974, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_fe64c975d6114db39410b61879673177(__frontier_1951_stored_1977, _frontier_1951, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, __frontier_1951_use_dense_1974)
                        __frontier_1951_stored_1977 = glam_release!(__frontier_1951_stored_1977, glam_args)
                        if __frontier_1951_use_dense_1974[]
                            __frontier_1951_alt_1971 = glam_release!(__frontier_1951_alt_1971, glam_args)
                            __frontier_1951_alt_1971 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1951, 0), ))
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_use_dense_1974, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_1203db65439d4b30b1523edcee242dfc(_frontier_1951, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_use_dense_1974, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, __frontier_1951_alt_1971, finch_size(_frontier_1951, 0))
                        end
                    end
                    __frontier_1951_in_dense_1973 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_044d2dbfefdd463b92b1b7e098e0278e(__frontier_1951_use_dense_1974, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, __frontier_1951_in_dense_1973)
                    __frontier_1951_use_dense_1974 = glam_release!(__frontier_1951_use_dense_1974, glam_args)
                else
                    _visited_use_dense_1967 = glam_release!(_visited_use_dense_1967, glam_args)
                    if __frontier_1951_in_dense_1973[]
                        __frontier_1951_in_dense_1973 = glam_release!(__frontier_1951_in_dense_1973, glam_args)
                        _visited_stored_2003 = glam_dimension_size(visited, 0)
                        __frontier_1951_alt_1971 = glam_release!(__frontier_1951_alt_1971, glam_args)
                        _push_pull_cost_2006 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2007 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2008 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _push_pull_condition_2008, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_28a86f4b1c074686ad90e379da59b146(_G_T_1990, _visited_stored_2003, _frontier_alt_1957, __G_T_2002_stored_2004, G, _G_stored_1992, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _frontier_1951, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, frontier, level, level_idx, visited, _push_pull_cost_2006, _push_pull_cost_2007, _push_pull_condition_2008)
                        _push_pull_cost_2006 = glam_release!(_push_pull_cost_2006, glam_args)
                        _push_pull_cost_2007 = glam_release!(_push_pull_cost_2007, glam_args)
                        _visited_stored_2003 = glam_release!(_visited_stored_2003, glam_args)
                        if _push_pull_condition_2008[]
                            _push_pull_condition_2008 = glam_release!(_push_pull_condition_2008, glam_args)
                            __frontier_1951_alt_1971 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_1990, 0), ))
                            _short_circuit_3382 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_13ac1c913ef84743b6412474b004b620(_frontier_alt_1957, _G_T_1990, visited, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _G_stored_1992, _frontier_1951, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, __frontier_1951_alt_1971, _short_circuit_3382, finch_size(_frontier_alt_1957, 0), finch_size(_G_T_1990, 0))
                            _short_circuit_3382 = glam_release!(_short_circuit_3382, glam_args)
                        else
                            _push_pull_condition_2008 = glam_release!(_push_pull_condition_2008, glam_args)
                            __frontier_1951_alt_1971 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_d687c30d62614cb0a5b976ba62237550(_frontier_alt_1957, G, visited, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, frontier, level, level_idx, __frontier_1951_alt_1971, finch_size(_frontier_alt_1957, 0), finch_size(G, 1))
                        end
                        __frontier_1951_nnz_1980 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_1951_use_dense_1978 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_1951_to_sparse_1979 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_to_sparse_1979, __frontier_1951_use_dense_1978, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_680c49c5c9c940e5bd54f2eacbdb7cab(__frontier_1951_alt_1971, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, __frontier_1951_nnz_1980, __frontier_1951_use_dense_1978, __frontier_1951_to_sparse_1979, finch_size(__frontier_1951_alt_1971, 0))
                        __frontier_1951_nnz_1980 = glam_release!(__frontier_1951_nnz_1980, glam_args)
                        if __frontier_1951_to_sparse_1979[]
                            __frontier_1951_to_sparse_1979 = glam_release!(__frontier_1951_to_sparse_1979, glam_args)
                            _frontier_1951 = glam_release!(_frontier_1951, glam_args)
                            _frontier_1951 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_1951_alt_1971, 0), ))
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_use_dense_1978, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_d4d4c138f7304d289b9b112343da8595(__frontier_1951_alt_1971, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_use_dense_1978, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, _frontier_1951, finch_size(__frontier_1951_alt_1971, 0))
                        else
                            __frontier_1951_to_sparse_1979 = glam_release!(__frontier_1951_to_sparse_1979, glam_args)
                        end
                    else
                        __frontier_1951_in_dense_1973 = glam_release!(__frontier_1951_in_dense_1973, glam_args)
                        _visited_stored_2010 = glam_dimension_size(visited, 0)
                        _frontier_1951 = glam_release!(_frontier_1951, glam_args)
                        _push_pull_cost_2013 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2014 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2015 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _push_pull_condition_2015, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_41f91a933f8a4e798f09f4e207a3e56f(_G_T_1990, _visited_stored_2010, _frontier_alt_1957, __G_T_2009_stored_2011, G, _G_stored_1992, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, frontier, level, level_idx, visited, _push_pull_cost_2013, _push_pull_cost_2014, _push_pull_condition_2015)
                        _push_pull_cost_2013 = glam_release!(_push_pull_cost_2013, glam_args)
                        _push_pull_cost_2014 = glam_release!(_push_pull_cost_2014, glam_args)
                        _visited_stored_2010 = glam_release!(_visited_stored_2010, glam_args)
                        if _push_pull_condition_2015[]
                            _push_pull_condition_2015 = glam_release!(_push_pull_condition_2015, glam_args)
                            _frontier_1951 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_1990, 0), ))
                            _short_circuit_3669 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_2bae63e9b3a14765ba47386b18f538a9(_frontier_alt_1957, _G_T_1990, visited, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_stored_1992, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, _frontier_1951, _short_circuit_3669, finch_size(_frontier_alt_1957, 0), finch_size(_G_T_1990, 0))
                            _short_circuit_3669 = glam_release!(_short_circuit_3669, glam_args)
                        else
                            _push_pull_condition_2015 = glam_release!(_push_pull_condition_2015, glam_args)
                            _frontier_1951 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_ea5b329ff68e4da4b0e65034b1918121(_frontier_alt_1957, G, visited, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, frontier, level, level_idx, _frontier_1951, finch_size(_frontier_alt_1957, 0), finch_size(G, 1))
                        end
                        __frontier_1951_stored_1981 = glam_dimension_size(_frontier_1951, 0)
                        __frontier_1951_use_dense_1978 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_use_dense_1978, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_fe64c975d6114db39410b61879673177(__frontier_1951_stored_1981, _frontier_1951, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, __frontier_1951_use_dense_1978)
                        __frontier_1951_stored_1981 = glam_release!(__frontier_1951_stored_1981, glam_args)
                        if __frontier_1951_use_dense_1978[]
                            __frontier_1951_alt_1971 = glam_release!(__frontier_1951_alt_1971, glam_args)
                            __frontier_1951_alt_1971 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1951, 0), ))
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_use_dense_1978, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_1203db65439d4b30b1523edcee242dfc(_frontier_1951, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_use_dense_1978, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, __frontier_1951_alt_1971, finch_size(_frontier_1951, 0))
                        end
                    end
                    __frontier_1951_in_dense_1973 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_044d2dbfefdd463b92b1b7e098e0278e(__frontier_1951_use_dense_1978, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, __frontier_1951_in_dense_1973)
                    __frontier_1951_use_dense_1978 = glam_release!(__frontier_1951_use_dense_1978, glam_args)
                end
            else
                (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_37c54c19127a445ca7f5548202f70fe9(level, frontier, level_idx, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, visited, finch_size(frontier, 0))
                if _visited_in_dense_1966[]
                    _visited_in_dense_1966 = glam_release!(_visited_in_dense_1966, glam_args)
                    _visited_use_dense_1969 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_use_dense_1969, G, frontier, level, level_idx, visited, ) = kernel_10f454e00dd34ee9943b33b26fe4611c(_visited_alt_1964, frontier, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, G, level, level_idx, visited, _visited_use_dense_1969, finch_size(frontier, 0))
                else
                    _visited_in_dense_1966 = glam_release!(_visited_in_dense_1966, glam_args)
                    (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, G, frontier, level, level_idx, visited, ) = kernel_259f71b84dfc4b1b81c09eb7a1953624(visited, frontier, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, G, level, level_idx, finch_size(frontier, 0))
                    _visited_stored_1970 = glam_dimension_size(visited, 0)
                    _visited_use_dense_1969 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_use_dense_1969, G, frontier, level, level_idx, visited, ) = kernel_042458bccec741b58784a34dc1245934(_visited_stored_1970, visited, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, G, frontier, level, level_idx, _visited_use_dense_1969)
                    _visited_stored_1970 = glam_release!(_visited_stored_1970, glam_args)
                    if _visited_use_dense_1969[]
                        _visited_alt_1964 = glam_release!(_visited_alt_1964, glam_args)
                        _visited_alt_1964 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), ))
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_use_dense_1969, G, frontier, level, level_idx, visited, ) = kernel_c787fa556248452f9eab8ae96a985610(visited, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_use_dense_1969, G, frontier, level, level_idx, _visited_alt_1964, finch_size(visited, 0))
                    end
                end
                _visited_in_dense_1966 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, _visited_use_dense_1969, G, frontier, level, level_idx, visited, ) = kernel_c902d539b0a84d79a0ebefecef12f799(_visited_use_dense_1969, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, G, frontier, level, level_idx, visited, _visited_in_dense_1966)
                if _visited_use_dense_1969[]
                    _visited_use_dense_1969 = glam_release!(_visited_use_dense_1969, glam_args)
                    if __frontier_1951_in_dense_1973[]
                        __frontier_1951_in_dense_1973 = glam_release!(__frontier_1951_in_dense_1973, glam_args)
                        _frontier_stored_2017 = glam_dimension_size(frontier, 0)
                        __frontier_1951_alt_1971 = glam_release!(__frontier_1951_alt_1971, glam_args)
                        _push_pull_cost_2020 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2021 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2022 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _push_pull_condition_2022, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_89077166dd264326bf1d9c36d4d4aac7(_G_T_1990, _visited_alt_1964, _frontier_stored_2017, __G_T_2016_stored_2018, G, _G_stored_1992, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_in_dense_1966, frontier, level, level_idx, visited, _push_pull_cost_2020, _push_pull_cost_2021, _push_pull_condition_2022)
                        _frontier_stored_2017 = glam_release!(_frontier_stored_2017, glam_args)
                        _push_pull_cost_2020 = glam_release!(_push_pull_cost_2020, glam_args)
                        _push_pull_cost_2021 = glam_release!(_push_pull_cost_2021, glam_args)
                        if _push_pull_condition_2022[]
                            _push_pull_condition_2022 = glam_release!(_push_pull_condition_2022, glam_args)
                            __frontier_1951_alt_1971 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_1990, 0), ))
                            _short_circuit_4290 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_0dff2c43ab1641cab57f52919701c52a(frontier, _G_T_1990, _visited_alt_1964, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_in_dense_1966, G, level, level_idx, visited, __frontier_1951_alt_1971, _short_circuit_4290, finch_size(frontier, 0), finch_size(_G_T_1990, 0))
                            _short_circuit_4290 = glam_release!(_short_circuit_4290, glam_args)
                        else
                            _push_pull_condition_2022 = glam_release!(_push_pull_condition_2022, glam_args)
                            __frontier_1951_alt_1971 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_c5825426d4cb4e7ab948c90204146c2c(frontier, G, _visited_alt_1964, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_in_dense_1966, level, level_idx, visited, __frontier_1951_alt_1971, finch_size(frontier, 0), finch_size(G, 1))
                        end
                        __frontier_1951_nnz_1984 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_1951_use_dense_1982 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_1951_to_sparse_1983 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_to_sparse_1983, __frontier_1951_use_dense_1982, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_680c49c5c9c940e5bd54f2eacbdb7cab(__frontier_1951_alt_1971, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, __frontier_1951_nnz_1984, __frontier_1951_use_dense_1982, __frontier_1951_to_sparse_1983, finch_size(__frontier_1951_alt_1971, 0))
                        __frontier_1951_nnz_1984 = glam_release!(__frontier_1951_nnz_1984, glam_args)
                        if __frontier_1951_to_sparse_1983[]
                            __frontier_1951_to_sparse_1983 = glam_release!(__frontier_1951_to_sparse_1983, glam_args)
                            _frontier_1951 = glam_release!(_frontier_1951, glam_args)
                            _frontier_1951 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_1951_alt_1971, 0), ))
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_use_dense_1982, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_d4d4c138f7304d289b9b112343da8595(__frontier_1951_alt_1971, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_use_dense_1982, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, _frontier_1951, finch_size(__frontier_1951_alt_1971, 0))
                        else
                            __frontier_1951_to_sparse_1983 = glam_release!(__frontier_1951_to_sparse_1983, glam_args)
                        end
                    else
                        __frontier_1951_in_dense_1973 = glam_release!(__frontier_1951_in_dense_1973, glam_args)
                        _frontier_stored_2024 = glam_dimension_size(frontier, 0)
                        _frontier_1951 = glam_release!(_frontier_1951, glam_args)
                        _push_pull_cost_2027 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2028 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2029 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _push_pull_condition_2029, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_01a9e56f24994176a38bef6b6b6cdf85(_G_T_1990, _visited_alt_1964, _frontier_stored_2024, __G_T_2023_stored_2025, G, _G_stored_1992, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _frontier_alt_1957, _frontier_in_dense_1959, _visited_in_dense_1966, frontier, level, level_idx, visited, _push_pull_cost_2027, _push_pull_cost_2028, _push_pull_condition_2029)
                        _frontier_stored_2024 = glam_release!(_frontier_stored_2024, glam_args)
                        _push_pull_cost_2027 = glam_release!(_push_pull_cost_2027, glam_args)
                        _push_pull_cost_2028 = glam_release!(_push_pull_cost_2028, glam_args)
                        if _push_pull_condition_2029[]
                            _push_pull_condition_2029 = glam_release!(_push_pull_condition_2029, glam_args)
                            _frontier_1951 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_1990, 0), ))
                            _short_circuit_4577 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_d7f5af7dcb144bbfafa48cc0d5423aec(frontier, _G_T_1990, _visited_alt_1964, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _visited_in_dense_1966, G, level, level_idx, visited, _frontier_1951, _short_circuit_4577, finch_size(frontier, 0), finch_size(_G_T_1990, 0))
                            _short_circuit_4577 = glam_release!(_short_circuit_4577, glam_args)
                        else
                            _push_pull_condition_2029 = glam_release!(_push_pull_condition_2029, glam_args)
                            _frontier_1951 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_428cd1bc36054490b5ac06106e3da934(frontier, G, _visited_alt_1964, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _visited_in_dense_1966, level, level_idx, visited, _frontier_1951, finch_size(frontier, 0), finch_size(G, 1))
                        end
                        __frontier_1951_stored_1985 = glam_dimension_size(_frontier_1951, 0)
                        __frontier_1951_use_dense_1982 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_use_dense_1982, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_fe64c975d6114db39410b61879673177(__frontier_1951_stored_1985, _frontier_1951, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, __frontier_1951_use_dense_1982)
                        __frontier_1951_stored_1985 = glam_release!(__frontier_1951_stored_1985, glam_args)
                        if __frontier_1951_use_dense_1982[]
                            __frontier_1951_alt_1971 = glam_release!(__frontier_1951_alt_1971, glam_args)
                            __frontier_1951_alt_1971 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1951, 0), ))
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_use_dense_1982, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_1203db65439d4b30b1523edcee242dfc(_frontier_1951, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_use_dense_1982, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, __frontier_1951_alt_1971, finch_size(_frontier_1951, 0))
                        end
                    end
                    __frontier_1951_in_dense_1973 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_044d2dbfefdd463b92b1b7e098e0278e(__frontier_1951_use_dense_1982, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, __frontier_1951_in_dense_1973)
                    __frontier_1951_use_dense_1982 = glam_release!(__frontier_1951_use_dense_1982, glam_args)
                else
                    _visited_use_dense_1969 = glam_release!(_visited_use_dense_1969, glam_args)
                    if __frontier_1951_in_dense_1973[]
                        __frontier_1951_in_dense_1973 = glam_release!(__frontier_1951_in_dense_1973, glam_args)
                        _visited_stored_2031 = glam_dimension_size(visited, 0)
                        __frontier_1951_alt_1971 = glam_release!(__frontier_1951_alt_1971, glam_args)
                        _frontier_stored_2032 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_2035 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2036 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2037 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _push_pull_condition_2037, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_75d9571554de44a2958e72a630268d18(_G_T_1990, _visited_stored_2031, _frontier_stored_2032, __G_T_2030_stored_2033, G, _G_stored_1992, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2038_stored_2041, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, frontier, level, level_idx, visited, _push_pull_cost_2035, _push_pull_cost_2036, _push_pull_condition_2037)
                        _frontier_stored_2032 = glam_release!(_frontier_stored_2032, glam_args)
                        _push_pull_cost_2035 = glam_release!(_push_pull_cost_2035, glam_args)
                        _push_pull_cost_2036 = glam_release!(_push_pull_cost_2036, glam_args)
                        _visited_stored_2031 = glam_release!(_visited_stored_2031, glam_args)
                        if _push_pull_condition_2037[]
                            _push_pull_condition_2037 = glam_release!(_push_pull_condition_2037, glam_args)
                            __frontier_1951_alt_1971 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_1990, 0), ))
                            _short_circuit_4920 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_41d3fd0f2bf245de852c76d5433d17f4(frontier, _G_T_1990, visited, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, level, level_idx, __frontier_1951_alt_1971, _short_circuit_4920, finch_size(frontier, 0), finch_size(_G_T_1990, 0))
                            _short_circuit_4920 = glam_release!(_short_circuit_4920, glam_args)
                        else
                            _push_pull_condition_2037 = glam_release!(_push_pull_condition_2037, glam_args)
                            __frontier_1951_alt_1971 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_162161a7a12d42d986b49ef01c612ad8(frontier, G, visited, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, level, level_idx, __frontier_1951_alt_1971, finch_size(frontier, 0), finch_size(G, 1))
                        end
                        __frontier_1951_nnz_1988 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_1951_use_dense_1986 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_1951_to_sparse_1987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_to_sparse_1987, __frontier_1951_use_dense_1986, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_680c49c5c9c940e5bd54f2eacbdb7cab(__frontier_1951_alt_1971, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, __frontier_1951_nnz_1988, __frontier_1951_use_dense_1986, __frontier_1951_to_sparse_1987, finch_size(__frontier_1951_alt_1971, 0))
                        __frontier_1951_nnz_1988 = glam_release!(__frontier_1951_nnz_1988, glam_args)
                        if __frontier_1951_to_sparse_1987[]
                            __frontier_1951_to_sparse_1987 = glam_release!(__frontier_1951_to_sparse_1987, glam_args)
                            _frontier_1951 = glam_release!(_frontier_1951, glam_args)
                            _frontier_1951 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_1951_alt_1971, 0), ))
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_use_dense_1986, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_d4d4c138f7304d289b9b112343da8595(__frontier_1951_alt_1971, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_use_dense_1986, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, _frontier_1951, finch_size(__frontier_1951_alt_1971, 0))
                        else
                            __frontier_1951_to_sparse_1987 = glam_release!(__frontier_1951_to_sparse_1987, glam_args)
                        end
                    else
                        __frontier_1951_in_dense_1973 = glam_release!(__frontier_1951_in_dense_1973, glam_args)
                        _visited_stored_2039 = glam_dimension_size(visited, 0)
                        _frontier_1951 = glam_release!(_frontier_1951, glam_args)
                        _frontier_stored_2040 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_2043 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2044 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_2045 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _push_pull_condition_2045, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_4cdccce240a34c7387e255875a05def3(_G_T_1990, _visited_stored_2039, _frontier_stored_2040, __G_T_2038_stored_2041, G, _G_stored_1992, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __frontier_1951_alt_1971, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, frontier, level, level_idx, visited, _push_pull_cost_2043, _push_pull_cost_2044, _push_pull_condition_2045)
                        _frontier_stored_2040 = glam_release!(_frontier_stored_2040, glam_args)
                        _push_pull_cost_2043 = glam_release!(_push_pull_cost_2043, glam_args)
                        _push_pull_cost_2044 = glam_release!(_push_pull_cost_2044, glam_args)
                        _visited_stored_2039 = glam_release!(_visited_stored_2039, glam_args)
                        if _push_pull_condition_2045[]
                            _push_pull_condition_2045 = glam_release!(_push_pull_condition_2045, glam_args)
                            _frontier_1951 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_1990, 0), ))
                            _short_circuit_5209 = Finch.ShortCircuitScalar{false, Bool}()
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_5ee0206bb30540898c54306eaf5aa71e(frontier, _G_T_1990, visited, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, level, level_idx, _frontier_1951, _short_circuit_5209, finch_size(frontier, 0), finch_size(_G_T_1990, 0))
                            _short_circuit_5209 = glam_release!(_short_circuit_5209, glam_args)
                        else
                            _push_pull_condition_2045 = glam_release!(_push_pull_condition_2045, glam_args)
                            _frontier_1951 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_f0e0fcff7ddf4550acd6bd00c74e1ca2(frontier, G, visited, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, level, level_idx, _frontier_1951, finch_size(frontier, 0), finch_size(G, 1))
                        end
                        __frontier_1951_stored_1989 = glam_dimension_size(_frontier_1951, 0)
                        __frontier_1951_use_dense_1986 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_use_dense_1986, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_fe64c975d6114db39410b61879673177(__frontier_1951_stored_1989, _frontier_1951, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, __frontier_1951_use_dense_1986)
                        __frontier_1951_stored_1989 = glam_release!(__frontier_1951_stored_1989, glam_args)
                        if __frontier_1951_use_dense_1986[]
                            __frontier_1951_alt_1971 = glam_release!(__frontier_1951_alt_1971, glam_args)
                            __frontier_1951_alt_1971 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1951, 0), ))
                            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_use_dense_1986, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_1203db65439d4b30b1523edcee242dfc(_frontier_1951, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_use_dense_1986, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, __frontier_1951_alt_1971, finch_size(_frontier_1951, 0))
                        end
                    end
                    __frontier_1951_in_dense_1973 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_044d2dbfefdd463b92b1b7e098e0278e(__frontier_1951_use_dense_1986, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, __frontier_1951_in_dense_1973)
                    __frontier_1951_use_dense_1986 = glam_release!(__frontier_1951_use_dense_1986, glam_args)
                end
            end
            if __frontier_1951_in_dense_1973[]
                if _frontier_in_dense_1959[]
                    _frontier_in_dense_1959 = glam_release!(_frontier_in_dense_1959, glam_args)
                    _frontier_alt_1957 = glam_release!(_frontier_alt_1957, glam_args)
                    _frontier_alt_1957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_1951_alt_1971, 0), ))
                    _frontier_nnz_1962 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_1960 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _frontier_to_sparse_1961 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_to_sparse_1961, _frontier_use_dense_1960, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_a9fe4c29aa0941a3a4a934b2ea0ca3cf(__frontier_1951_alt_1971, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, _frontier_alt_1957, _frontier_nnz_1962, _frontier_use_dense_1960, _frontier_to_sparse_1961, finch_size(__frontier_1951_alt_1971, 0))
                    _frontier_nnz_1962 = glam_release!(_frontier_nnz_1962, glam_args)
                    if _frontier_to_sparse_1961[]
                        _frontier_to_sparse_1961 = glam_release!(_frontier_to_sparse_1961, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_1951_alt_1971, 0), ))
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_use_dense_1960, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_aff56291fede44da9dd90fa6c3a7c601(__frontier_1951_alt_1971, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_use_dense_1960, _visited_alt_1964, _visited_in_dense_1966, G, level, level_idx, visited, frontier, finch_size(__frontier_1951_alt_1971, 0))
                    else
                        _frontier_to_sparse_1961 = glam_release!(_frontier_to_sparse_1961, glam_args)
                    end
                else
                    _frontier_in_dense_1959 = glam_release!(_frontier_in_dense_1959, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__frontier_1951_alt_1971, 0), ))
                    (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_7e5ee8b5b93a4dd2977e72e36caa7fef(__frontier_1951_alt_1971, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _visited_alt_1964, _visited_in_dense_1966, G, level, level_idx, visited, frontier, finch_size(__frontier_1951_alt_1971, 0))
                    _frontier_stored_1963 = glam_dimension_size(frontier, 0)
                    _frontier_use_dense_1960 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_use_dense_1960, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_a3c35bfde88e4b46b07633308d5e7da4(_frontier_stored_1963, frontier, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _visited_alt_1964, _visited_in_dense_1966, G, level, level_idx, visited, _frontier_use_dense_1960)
                    _frontier_stored_1963 = glam_release!(_frontier_stored_1963, glam_args)
                    if _frontier_use_dense_1960[]
                        _frontier_alt_1957 = glam_release!(_frontier_alt_1957, glam_args)
                        _frontier_alt_1957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), ))
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_use_dense_1960, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_d63b921cf9284a40900df927d99165e2(frontier, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_use_dense_1960, _visited_alt_1964, _visited_in_dense_1966, G, level, level_idx, visited, _frontier_alt_1957, finch_size(frontier, 0))
                    end
                end
            else
                if _frontier_in_dense_1959[]
                    _frontier_in_dense_1959 = glam_release!(_frontier_in_dense_1959, glam_args)
                    _frontier_alt_1957 = glam_release!(_frontier_alt_1957, glam_args)
                    _frontier_alt_1957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1951, 0), ))
                    _frontier_nnz_1962 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_1960 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _frontier_to_sparse_1961 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_to_sparse_1961, _frontier_use_dense_1960, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_64dbcc2e800949049fe794171b758b52(_frontier_1951, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, _frontier_alt_1957, _frontier_nnz_1962, _frontier_use_dense_1960, _frontier_to_sparse_1961, finch_size(_frontier_1951, 0), finch_size(_frontier_alt_1957, 0))
                    _frontier_nnz_1962 = glam_release!(_frontier_nnz_1962, glam_args)
                    if _frontier_to_sparse_1961[]
                        _frontier_to_sparse_1961 = glam_release!(_frontier_to_sparse_1961, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_alt_1957, 0), ))
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_use_dense_1960, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_bae0e2f7f3ce4509b98fd2ca6999303a(_frontier_alt_1957, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_use_dense_1960, _visited_alt_1964, _visited_in_dense_1966, G, level, level_idx, visited, frontier, finch_size(_frontier_alt_1957, 0))
                    else
                        _frontier_to_sparse_1961 = glam_release!(_frontier_to_sparse_1961, glam_args)
                    end
                else
                    _frontier_in_dense_1959 = glam_release!(_frontier_in_dense_1959, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_frontier_1951, 0), ))
                    (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_18fc6719afef433397c947b35bc13ba7(_frontier_1951, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_alt_1957, _visited_alt_1964, _visited_in_dense_1966, G, level, level_idx, visited, frontier, finch_size(_frontier_1951, 0))
                    _frontier_stored_1963 = glam_dimension_size(frontier, 0)
                    _frontier_use_dense_1960 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_use_dense_1960, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_a3c35bfde88e4b46b07633308d5e7da4(_frontier_stored_1963, frontier, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _visited_alt_1964, _visited_in_dense_1966, G, level, level_idx, visited, _frontier_use_dense_1960)
                    _frontier_stored_1963 = glam_release!(_frontier_stored_1963, glam_args)
                    if _frontier_use_dense_1960[]
                        _frontier_alt_1957 = glam_release!(_frontier_alt_1957, glam_args)
                        _frontier_alt_1957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_1951, 0), ))
                        (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_use_dense_1960, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_4bdc0f9b55de4933b0c39bcf3e4570bc(_frontier_1951, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_use_dense_1960, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, _frontier_alt_1957, finch_size(_frontier_1951, 0))
                    end
                end
            end
            _frontier_in_dense_1959 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _frontier_use_dense_1960, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, ) = kernel_0309417011a44d268d8adc8f3293aa72(_frontier_use_dense_1960, level_idx, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, visited, _frontier_in_dense_1959)
            if _frontier_use_dense_1960[]
                _frontier_use_dense_1960 = glam_release!(_frontier_use_dense_1960, glam_args)
                nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, nonempty, visited, ) = kernel_40b16ada0d77461d913f889da086028f(_frontier_alt_1957, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, visited, nonempty, finch_size(_frontier_alt_1957, 0))
            else
                _frontier_use_dense_1960 = glam_release!(_frontier_use_dense_1960, glam_args)
                nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, frontier, level, level_idx, nonempty, visited, ) = kernel_57fb3eaa92af43449d70083affd3ce2f(frontier, __G_T_1990_stored_1991, __G_T_1996_stored_1997, __G_T_2002_stored_2004, __G_T_2009_stored_2011, __G_T_2016_stored_2018, __G_T_2023_stored_2025, __G_T_2030_stored_2033, __G_T_2038_stored_2041, __frontier_1951_alt_1971, __frontier_1951_in_dense_1973, _G_T_1990, _G_stored_1992, _frontier_1951, _frontier_alt_1957, _frontier_in_dense_1959, _visited_alt_1964, _visited_in_dense_1966, G, level, level_idx, visited, nonempty, finch_size(frontier, 0))
            end
        end
        nonempty = glam_release!(nonempty, glam_args)
        break
    end
    nonempty = glam_release!(nonempty, glam_args)
    __frontier_1951_alt_1971 = glam_release!(__frontier_1951_alt_1971, glam_args)
    _frontier_1951 = glam_release!(_frontier_1951, glam_args)
    _frontier_alt_1957 = glam_release!(_frontier_alt_1957, glam_args)
    _visited_alt_1964 = glam_release!(_visited_alt_1964, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    visited = glam_release!(visited, glam_args)
    if _frontier_in_dense_1959[]
        _frontier_in_dense_1959 = glam_release!(_frontier_in_dense_1959, glam_args)
    else
        _frontier_in_dense_1959 = glam_release!(_frontier_in_dense_1959, glam_args)
    end
    if _visited_in_dense_1966[]
        _visited_in_dense_1966 = glam_release!(_visited_in_dense_1966, glam_args)
    else
        _visited_in_dense_1966 = glam_release!(_visited_in_dense_1966, glam_args)
    end
    if __frontier_1951_in_dense_1973[]
        __frontier_1951_in_dense_1973 = glam_release!(__frontier_1951_in_dense_1973, glam_args)
    else
        __frontier_1951_in_dense_1973 = glam_release!(__frontier_1951_in_dense_1973, glam_args)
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
