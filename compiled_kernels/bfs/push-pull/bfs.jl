module Glam_bfs

using Finch

const GLAM_ARG_NAMES = ("G", "source", )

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

# Random numbers inside Finch kernels, as LAGraph makes them (LAGraph_Random.c).
# The states are the 64 bits of an Int64 or UInt64 as an unsigned integer, so
# >> is a logical shift and arithmetic wraps. An Int64 state is reinterpreted,
# returning the Int64 with the bits of the result.

# The state after x of the xorshift64 generator (Marsaglia, "Xorshift RNGs",
# 2003), as LAGraph_Random_Next advances its states.
@inline function glam_xorshift64(x::Union{Int64, UInt64})
    s = x % UInt64
    s ⊻= s << 13
    s ⊻= s >> 7
    s ⊻= s << 17
    return s % typeof(x)
end

# splitmix64 (mix64variant13) of x, the state LAGraph_Random_Seed gives the
# entry i of its State vector for seed when x = i + seed.
@inline function glam_splitmix64(x::Union{Int64, UInt64})
    z = (x % UInt64) + 0x9E3779B97F4A7C15
    z = (z ⊻ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ⊻ (z >> 27)) * 0x94D049BB133111EB
    return (z ⊻ (z >> 31)) % typeof(x)
end

# a, as an unsigned integer, divided by b in Float64, as C divides a uint64_t
# cast to double.
@inline glam_udiv(a::Union{Int64, UInt64}, b) = Float64(a % UInt64) / Float64(b)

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

# The extent of axis `axis` of A, 0-based, as an Int64 scalar with fill 0.
function glam_size(A, axis)
    return Finch.Tensor(Finch.ElementLevel(0, Int64[size(A)[ndims(A) - axis]]))
end

# The positions lvl stores per position of the level above it.
glam_child_positions(lvl::Finch.DenseLevel) = lvl.shape

function glam_child_positions(lvl::Union{Finch.SparseListLevel, Finch.SparseHashLevel})
    ptr = lvl.ptr
    return (ptr[end] - ptr[1]) / (length(ptr) - 1)
end

# A byte map sets ptr only at the bounds of the parents it stores under, so an
# empty last parent leaves ptr[end] at 0. srt holds exactly the positions it
# stores once frozen.
function glam_child_positions(lvl::Finch.SparseByteMapLevel)
    return length(lvl.srt) / (length(lvl.ptr) - 1)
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

# Ranges the GLAM backend builds outside of Finch kernels.

# The Dense Int64 vector 0, 1, ..., n - 1 with fill 0, where n is a scalar:
# entry i holds its own 0-based index.
function glam_arange(n)
    n = Int(n[])
    return Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, collect(0:(n - 1))), n))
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

# The entries of a tensor which are not fill, which the GLAM kernels writing
# a registered dense tensor count.

# The positions level `level` of A holds per position of the level above it,
# 0-based and the innermost level by default, as a Float64 scalar with fill
# 0.0, where count holds the entries of A which are not fill. The innermost
# level holds those entries, spread over the positions of the levels above
# it, and every other level holds the positions it stores.
function glam_nnz(A, count, level = ndims(A) - 1)
    level < ndims(A) - 1 && return glam_dimension_size(A, level)
    # The levels above the innermost are the Julia axes after the first.
    outer = prod(size(A)[2:end]; init = 1)
    return Finch.Tensor(Finch.ElementLevel(0.0, Float64[count[] / outer]))
end

# The entries of A which are not its fill, as an Int64 scalar with fill 0.
function glam_count_nnz(A)
    fill = Finch.fill_value(A)
    n = count(x -> !isequal(x, fill), A)
    return Finch.Tensor(Finch.ElementLevel(0, Int64[n]))
end

# block kernel 0
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#2985 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#2985_local#3126 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, frontier, level, level_idx, nonempty, unvisited, #unvisited_nnz_count#2985
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Scalar{0, Int64}(0)
        v10 = 1
    Finch.@finch_kernel function kernel_41116f92d35640969420db5379b7223c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
        if !isequal(true,false)
            v0[identity(v1[] + 1)] <<Finch.initwrite(false)>>= true
        end
        v8 .= 0
        for v14 = 1:v10
            v2[v14] := true
            v8[] += !isequal(true,false)
        end
        v5[] := 1
        v6[] := true
        v7 .= 0
        v7[] := v8[]
        return v3,v0,v4,v5,v6,v2,v7
    end
end)

# block kernel 1
# arguments: ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2973 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, #G_T#2960, #G_stored#2963, #frontier#2957, #frontier_alt#2971, #frontier_in_dense#2973, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_44c7e927141a4ab9ac1a1888f904448e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := false
        return v0,v1,v2,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 2
# arguments: ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2973 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, #G_T#2960, #G_stored#2963, #frontier#2957, #frontier_alt#2971, #frontier_in_dense#2973, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_46c6b3aaa5b146f2ae15d2f558b04418(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := true
        return v0,v1,v2,v3,v4,v5,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 3
# arguments: ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2973 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #frontier#2957, #frontier_alt#2971, #frontier_in_dense#2973, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_324cab3f28dc484eab0ebb7a6e7aef57(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := false
        return v0,v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 4
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #level_idx_local#3297 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
    Finch.@finch_kernel function kernel_dfcb59f990f94bb88985c7a215557446(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= 0
        v21[] := v2[]
        for v33 = 1:v22
            v0[v33] |= (v1[v33] * v21[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v16,v17,v18,v19,v0,v2,v20
    end
end)

# block kernel 5
# arguments: #unvisited_stored#2989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2971_size#2988 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#2987 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#2990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2986 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_use_dense#2986, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_96a99472e3784cbf91477042f7a8fc51(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min(min(v0[],max(v1[],1)),v2[])
        v24[] := (v23[] > (0.04 * v2[]))
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v24,v18,v19,v20,v21,v22
    end
end)

# block kernel 6
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_count#2985 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#3473 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#3473_local#3531 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2985
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
    Finch.@finch_kernel function kernel_df6d18c11a32486e8f929b42b1761cfb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22 .= 0
        for v34 = 1:v23
            v22[] += Finch.and(v0[v34],v1[v34])
        end
        v20[] += -(v22[])
        for v35 = 1:v23
            v0[v35] &= !(v1[v35])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18,v19,v0,v20
    end
end)

# block kernel 7
# arguments: #unvisited_stored#2991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2992 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2986 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2993 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_to_sparse#2993, #unvisited_use_dense#2986, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_38dc7f09eddb4216b7b9e6f837dc120d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := (v0[] > (0.04 * v1[]))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v23,v22,v17,v18,v19,v20,v21
    end
end)

# block kernel 8
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2986 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_use_dense#2986, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_6ae953008ed44a278ffd24c12884c533(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v32 = 1:v21
            let v33 = v0[v32]
                if !isequal(v33,false)
                    v20[v32] <<Finch.initwrite(false)>>= v33
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20,v15,v16,v17,v18,v19,v0
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2986 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_use_dense#2986, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_4328a6a6d54d4c82b3d870386df0df6e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v32 = 1:v21
            let v33 = v1[v32]
                let v34 = v0[v32]
                    if !isequal(Finch.and(v34,!(v33)),false)
                        v20[v32] <<Finch.initwrite(false)>>= Finch.and(v34,!(v33))
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v20,v15,v16,v17,v18,v19,v0
    end
end)

# block kernel 10
# arguments: ##unvisited_alt#2982_stored#2995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2971_size#2988 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#2994 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2986 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_use_dense#2986, G, frontier, level, level_idx, unvisited
# reuses kernel_96a99472e3784cbf91477042f7a8fc51

# block kernel 11
# arguments: #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#2985 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#2985_local#3816 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2985
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
    Finch.@finch_kernel function kernel_a2b11615925e485d94666ece9ef7777e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= false
        v21 .= 0
        for v33 = 1:v22
            let v34 = v1[v33]
                let v35 = v0[v33]
                    v19[v33] <<Finch.initwrite(false)>>= Finch.and(v35,!(v34))
                    v21[] += !isequal(Finch.and(v35,!(v34)),false)
                end
            end
        end
        v20 .= 0
        v20[] := v21[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 12
# arguments: #unvisited_stored#2997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2998 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2986 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2999 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_to_sparse#2999, #unvisited_use_dense#2986, G, frontier, level, level_idx, unvisited
# reuses kernel_38dc7f09eddb4216b7b9e6f837dc120d

# block kernel 13
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2986 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_use_dense#2986, G, frontier, level, level_idx, unvisited
# reuses kernel_6ae953008ed44a278ffd24c12884c533

# block kernel 14
# arguments: #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2986 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_use_dense#2986, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_ca06dc291c114cd0b8155eb3313c7df0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v32 = 1:v21
            v0[v32] &= !(v1[v32])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 15
# arguments: #unvisited_use_dense#2986 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, #unvisited_use_dense#2986, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9a6bf1689b8d439192d80151576dcc73(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v0,v16,v17,v18,v19,v20
    end
end)

# block kernel 16
# arguments: #frontier_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2962 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2964 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_size#2965 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2967 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2968 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2970 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #push_pull_condition#2970, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cbee1bec72f6416f9bb96a17312e7a9d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v26[] := (max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1))
        v27[] := (max(min(v4[],v3[]),1) * max(min(min(v0[],v5[]),(v6[] / max(max(v0[],v5[]),1))),1))
        v28[] := (v26[] <= v27[])
        return v5,v7,v8,v9,v10,v11,v12,v2,v13,v14,v15,v16,v17,v18,v28,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 17
# arguments: ##frontier_alt#2971_size#3024 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#3025 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#3027 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2957_alt#3018_size#3023 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_est#3028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_use_dense#3022 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3022, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_23939441963749f38686fb7ed02087dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v26,v11,v12,v2,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

# block kernel 18
# arguments: #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2957_alt#3018_nnz_count#3021 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#2957_alt#3018_nnz_count#3021_local#4178 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited, ###frontier#2957_alt#3018_nnz_count#3021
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_2213d276b7c6459c987bed4b4b38b5fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
        v20 .= false
        for v34 = 1:v23
            let v35 = v0[v34]
                if !isequal(v35,false)
                    for v36 = 1:v25
                        v20[v36] |= Finch.and(Finch.and(v35,v1[v36,v34]),v2[v36])
                    end
                end
            end
        end
        v22 .= 0
        for v37 = 1:v25
            v22[] += !isequal(v20[v37],false)
        end
        v21 .= 0
        v21[] := v22[]
        return v3,v4,v5,v6,v7,v20,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v1,v17,v18,v19,v2,v21
    end
end)

# block kernel 19
# arguments: ###frontier#2957_alt#3018_stored#3029 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2957_alt#3018_size#3030 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_use_dense#3022 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2957_to_sparse#3031 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_to_sparse#3031, ##frontier#2957_use_dense#3022, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8f96b1db72914b95b2c9cc6c06cc1703(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := (v0[] > (0.04 * v1[]))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !(v23[])
        return v2,v3,v4,v5,v6,v7,v24,v23,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 20
# arguments: ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_use_dense#3022 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3022, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
    Finch.@finch_kernel function kernel_2c0d4f6720ba4c65901821d86222dc4b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            let v34 = v0[v33]
                if !isequal(v34,false)
                    v21[v33] <<Finch.initwrite(false)>>= v34
                end
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 21
# arguments: #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_use_dense#3022 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3022, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_ce50c532c98746568b82ed092a03aa19(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v21 .= false
        for v33 = 1:v22
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v24
                        let v36 = v2[v35]
                            let v37 = v1[v35,v33]
                                if !isequal(Finch.and(Finch.and(v34,v37),v36),false)
                                    v21[v35] |= Finch.and(Finch.and(v34,v37),v36)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v0,v16,v17,v1,v18,v19,v20,v2
    end
end)

# block kernel 22
# arguments: ##frontier#2957_use_dense#3022 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ac00f5a1c5994d9bb4a745d06a4e0fca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v22,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 23
# arguments: ##G_T#2960_size#3034 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#3035 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2971_size#3036 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2957_alt#3018_size#3033 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_est#3038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_use_dense#3032 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3032, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6398ac7cd153465a802a7037cdd5c6ac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(min(v2[],v3[]),(v2[] / max(max(v2[],v3[]),1))),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v3,v6,v7,v8,v9,v26,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

# block kernel 24
# arguments: #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2957_alt#3018_nnz_count#3021 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#4477 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool), ####frontier#2957_alt#3018_nnz_count#3021_local#4537 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited, ###frontier#2957_alt#3018_nnz_count#3021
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
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_dbec581302824606a2e685a07bb21e11(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v20 .= false
        v23 .= 0
        for v35 = 1:v25
            let v36 = v2[v35]
                if !isequal(v36,false)
                    v22 .= false
                    for v37 = 1:v24
                        v22[] |= Finch.and(Finch.and(v0[v37],v1[v37,v35]),v36)
                    end
                    v20[v35] |= v22[]
                    v23[] += !isequal(v22[],false)
                end
            end
        end
        v21 .= 0
        v21[] := v23[]
        return v3,v4,v5,v6,v7,v20,v1,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v18,v19,v2,v21
    end
end)

# block kernel 25
# arguments: ###frontier#2957_alt#3018_stored#3039 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2957_alt#3018_size#3040 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_use_dense#3032 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2957_to_sparse#3041 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_to_sparse#3041, ##frontier#2957_use_dense#3032, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_8f96b1db72914b95b2c9cc6c06cc1703

# block kernel 26
# arguments: ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_use_dense#3032 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3032, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_2c0d4f6720ba4c65901821d86222dc4b

# block kernel 27
# arguments: #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_use_dense#3032 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#4540 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3032, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_e48223146db34296976ad9a50f03b812(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v21 .= false
        for v34 = 1:v24
            let v35 = v2[v34]
                if !isequal(v35,false)
                    v22 .= false
                    for v36 = 1:v23
                        v22[] |= Finch.and(Finch.and(v0[v36],v1[v36,v34]),v35)
                    end
                    if !isequal(v22[],false)
                        v21[v34] |= v22[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v21,v0,v15,v16,v17,v18,v19,v20,v2
    end
end)

# block kernel 28
# arguments: ##frontier#2957_use_dense#3032 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_ac00f5a1c5994d9bb4a745d06a4e0fca

# block kernel 29
# arguments: #frontier_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2962 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2964 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_size#2965 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2967 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2968 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2970 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #push_pull_condition#2970, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_cbee1bec72f6416f9bb96a17312e7a9d

# block kernel 30
# arguments: ##frontier_alt#2971_size#3044 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#3045 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#2982_stored#3047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2957_alt#3018_size#3043 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_est#3048 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_use_dense#3042 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3042, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6bcb2890c30c46c8afb265a6de065748(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v26,v11,v12,v13,v2,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

# block kernel 31
# arguments: #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2957_alt#3018_nnz_count#3021 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#2957_alt#3018_nnz_count#3021_local#4966 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited, ###frontier#2957_alt#3018_nnz_count#3021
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_45673c3f67584e9f97bd8205fc90037f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
        v20 .= false
        for v34 = 1:v23
            let v35 = v0[v34]
                if !isequal(v35,false)
                    for v36 = 1:v25
                        v20[v36] |= Finch.and(Finch.and(v35,v1[v36,v34]),v2[Finch.follow(v36)])
                    end
                end
            end
        end
        v22 .= 0
        for v37 = 1:v25
            v22[] += !isequal(v20[v37],false)
        end
        v21 .= 0
        v21[] := v22[]
        return v3,v4,v5,v6,v7,v20,v8,v9,v10,v11,v12,v13,v14,v0,v2,v15,v1,v16,v17,v18,v19,v21
    end
end)

# block kernel 32
# arguments: ###frontier#2957_alt#3018_stored#3049 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2957_alt#3018_size#3050 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_use_dense#3042 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2957_to_sparse#3051 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_to_sparse#3051, ##frontier#2957_use_dense#3042, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_8f96b1db72914b95b2c9cc6c06cc1703

# block kernel 33
# arguments: ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_use_dense#3042 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3042, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_2c0d4f6720ba4c65901821d86222dc4b

# block kernel 34
# arguments: #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_use_dense#3042 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3042, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_71e0811d8044484ca69851f5682a6ef8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v21 .= false
        for v33 = 1:v22
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v24
                        let v36 = v2[Finch.follow(v35)]
                            let v37 = v1[v35,v33]
                                if !isequal(Finch.and(Finch.and(v34,v37),v36),false)
                                    v21[v35] |= Finch.and(Finch.and(v34,v37),v36)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v0,v2,v16,v1,v17,v18,v19,v20
    end
end)

# block kernel 35
# arguments: ##frontier#2957_use_dense#3042 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_ac00f5a1c5994d9bb4a745d06a4e0fca

# block kernel 36
# arguments: ##G_T#2960_size#3054 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#2982_stored#3055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2971_size#3056 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2957_alt#3018_size#3053 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_est#3058 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_use_dense#3052 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3052, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_de7dff445ff44bde885b9c707994fd92(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(min(v2[],v3[]),(v2[] / max(max(v2[],v3[]),1))),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v3,v7,v8,v9,v26,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

# block kernel 37
# arguments: #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2957_alt#3018_nnz_count#3021 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#5265 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool), ####frontier#2957_alt#3018_nnz_count#3021_local#5325 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited, ###frontier#2957_alt#3018_nnz_count#3021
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
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_82cde8e948c648bc9dac71148748a845(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v20 .= false
        v23 .= 0
        for v35 = 1:v25
            let v36 = v2[v35]
                if !isequal(v36,false)
                    v22 .= false
                    for v37 = 1:v24
                        v22[] |= Finch.and(Finch.and(v0[v37],v1[v37,v35]),v36)
                    end
                    v20[v35] |= v22[]
                    v23[] += !isequal(v22[],false)
                end
            end
        end
        v21 .= 0
        v21[] := v23[]
        return v3,v4,v5,v6,v7,v20,v1,v8,v9,v10,v11,v12,v13,v0,v2,v14,v15,v16,v17,v18,v19,v21
    end
end)

# block kernel 38
# arguments: ###frontier#2957_alt#3018_stored#3059 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2957_alt#3018_size#3060 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_use_dense#3052 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2957_to_sparse#3061 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_to_sparse#3061, ##frontier#2957_use_dense#3052, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_8f96b1db72914b95b2c9cc6c06cc1703

# block kernel 39
# arguments: ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_use_dense#3052 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3052, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_2c0d4f6720ba4c65901821d86222dc4b

# block kernel 40
# arguments: #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_use_dense#3052 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#5328 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3052, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_12d9d5328165422f9535ac4b9be63272(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v21 .= false
        for v34 = 1:v24
            let v35 = v2[v34]
                if !isequal(v35,false)
                    v22 .= false
                    for v36 = 1:v23
                        v22[] |= Finch.and(Finch.and(v0[v36],v1[v36,v34]),v35)
                    end
                    if !isequal(v22[],false)
                        v21[v34] |= v22[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v21,v0,v2,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 41
# arguments: ##frontier#2957_use_dense#3052 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_ac00f5a1c5994d9bb4a745d06a4e0fca

# block kernel 42
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #level_idx_local#3354 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
    Finch.@finch_kernel function kernel_b049d9f8b05d4eb9a9f4d8084984e4ea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= 0
        v21[] := v2[]
        for v33 = 1:v22
            v0[v33] |= (v1[v33] * v21[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v1,v0,v2,v20
    end
end)

# block kernel 43
# arguments: #frontier_size#3002 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#3003 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_size#3001 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_negated#3004 :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #frontier_negated#3004, #unvisited_alt#2982, #unvisited_size#3001, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
    Finch.@finch_kernel function kernel_aa7a1ffccc3843b988fa75313e41cda1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v23[] := (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v23,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 44
# arguments: #unvisited_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_negated#3004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#3001 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#3006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#3000 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_use_dense#3000, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bec6f5c2b8b945daa95de808926b4b59(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min(min(v0[],max(v1[],1)),v2[])
        v24[] := (v23[] > (0.04 * v2[]))
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v24,v18,v19,v20,v21,v22
    end
end)

# block kernel 45
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_count#2985 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#5737 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#5737_local#5795 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2985
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
    Finch.@finch_kernel function kernel_e00918e51fb84f1183366e094d2e3260(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22 .= 0
        for v34 = 1:v23
            v22[] += Finch.and(v0[v34],v1[v34])
        end
        v20[] += -(v22[])
        for v35 = 1:v23
            v0[v35] &= !(v1[v35])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v1,v18,v19,v0,v20
    end
end)

# block kernel 46
# arguments: #unvisited_stored#3007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#3008 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#3000 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#3009 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_to_sparse#3009, #unvisited_use_dense#3000, G, frontier, level, level_idx, unvisited
# reuses kernel_38dc7f09eddb4216b7b9e6f837dc120d

# block kernel 47
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#3000 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_use_dense#3000, G, frontier, level, level_idx, unvisited
# reuses kernel_6ae953008ed44a278ffd24c12884c533

# block kernel 48
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#3000 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_use_dense#3000, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_5ebdd4f5c590474a99b7dfc4e50b3951(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v32 = 1:v21
            let v33 = v1[v32]
                let v34 = v0[v32]
                    if !isequal(Finch.and(v34,!(v33)),false)
                        v20[v32] <<Finch.initwrite(false)>>= Finch.and(v34,!(v33))
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v20,v16,v17,v1,v18,v19,v0
    end
end)

# block kernel 49
# arguments: #frontier_size#3002 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#3003 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_size#3010 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_negated#3011 :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #frontier_negated#3011, #unvisited_alt#2982, #unvisited_size#3010, G, frontier, level, level_idx, unvisited
# reuses kernel_aa7a1ffccc3843b988fa75313e41cda1

# block kernel 50
# arguments: ##unvisited_alt#2982_stored#3012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_negated#3011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#3010 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#3013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#3000 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_use_dense#3000, G, frontier, level, level_idx, unvisited
# reuses kernel_bec6f5c2b8b945daa95de808926b4b59

# block kernel 51
# arguments: #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#2985 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#2985_local#6139 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2985
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
    Finch.@finch_kernel function kernel_f530e8a3fa8f4f8d945e5e4c80f4496d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= false
        v21 .= 0
        for v33 = 1:v22
            let v34 = v1[v33]
                let v35 = v0[v33]
                    v19[v33] <<Finch.initwrite(false)>>= Finch.and(v35,!(v34))
                    v21[] += !isequal(Finch.and(v35,!(v34)),false)
                end
            end
        end
        v20 .= 0
        v20[] := v21[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v1,v17,v18,v19,v20
    end
end)

# block kernel 52
# arguments: #unvisited_stored#3014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#3015 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#3000 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#3016 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_to_sparse#3016, #unvisited_use_dense#3000, G, frontier, level, level_idx, unvisited
# reuses kernel_38dc7f09eddb4216b7b9e6f837dc120d

# block kernel 53
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#3000 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_use_dense#3000, G, frontier, level, level_idx, unvisited
# reuses kernel_6ae953008ed44a278ffd24c12884c533

# block kernel 54
# arguments: #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#3000 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_use_dense#3000, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_89a00b231ade45f09eef245b8d88d065(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v32 = 1:v21
            v0[v32] &= !(v1[v32])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v1,v18,v19,v20
    end
end)

# block kernel 55
# arguments: #unvisited_use_dense#3000 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, #unvisited_use_dense#3000, G, frontier, level, level_idx, unvisited
# reuses kernel_9a6bf1689b8d439192d80151576dcc73

# block kernel 56
# arguments: #frontier_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2962 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2964 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_size#2965 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2967 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2968 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2970 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #push_pull_condition#2970, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_cbee1bec72f6416f9bb96a17312e7a9d

# block kernel 57
# arguments: #frontier_stored#3064 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#3065 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#3067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2957_alt#3018_size#3063 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_est#3068 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_use_dense#3062 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3062, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e30acec165e84b46b6cc27a9db82f11b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v26,v11,v12,v13,v14,v2,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

# block kernel 58
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2957_alt#3018_nnz_count#3021 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#2957_alt#3018_nnz_count#3021_local#6501 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited, ###frontier#2957_alt#3018_nnz_count#3021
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_067e5cf0c67f48bebb2cdfe9ca0a7a5e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
        v20 .= false
        for v34 = 1:v23
            let v35 = v0[v34]
                if !isequal(v35,false)
                    for v36 = 1:v25
                        v20[v36] |= Finch.and(Finch.and(v35,v1[v36,v34]),v2[v36])
                    end
                end
            end
        end
        v22 .= 0
        for v37 = 1:v25
            v22[] += !isequal(v20[v37],false)
        end
        v21 .= 0
        v21[] := v22[]
        return v3,v4,v5,v6,v7,v20,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v1,v0,v18,v19,v2,v21
    end
end)

# block kernel 59
# arguments: ###frontier#2957_alt#3018_stored#3069 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2957_alt#3018_size#3070 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_use_dense#3062 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2957_to_sparse#3071 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_to_sparse#3071, ##frontier#2957_use_dense#3062, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_8f96b1db72914b95b2c9cc6c06cc1703

# block kernel 60
# arguments: ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_use_dense#3062 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3062, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_2c0d4f6720ba4c65901821d86222dc4b

# block kernel 61
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_use_dense#3062 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3062, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_5db423ff39e94f269afd23bd79d5c8bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v21 .= false
        for v33 = 1:v22
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v24
                        let v36 = v2[v35]
                            let v37 = v1[v35,v33]
                                if !isequal(Finch.and(Finch.and(v34,v37),v36),false)
                                    v21[v35] |= Finch.and(Finch.and(v34,v37),v36)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v16,v17,v18,v1,v0,v19,v20,v2
    end
end)

# block kernel 62
# arguments: ##frontier#2957_use_dense#3062 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_ac00f5a1c5994d9bb4a745d06a4e0fca

# block kernel 63
# arguments: ##G_T#2960_size#3074 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#3075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#3076 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#3078 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#2957_alt#3018_size#3073 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_est#3079 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_use_dense#3072 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3072, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c0c59c6dc0c447d5ad481c4cd5eafd31(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min((max(min(v0[],v1[]),1) * max(min(min(v2[],v3[]),(v4[] / max(max(v2[],v3[]),1))),1)),v5[])
        v27[] := (v26[] > (0.04 * v5[]))
        return v6,v7,v8,v3,v9,v10,v27,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 64
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2957_alt#3018_nnz_count#3021 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#6802 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool), ####frontier#2957_alt#3018_nnz_count#3021_local#6862 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited, ###frontier#2957_alt#3018_nnz_count#3021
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
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_7e6cddfeb84e4431893d9a0bcc6609e8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v20 .= false
        v23 .= 0
        for v35 = 1:v25
            let v36 = v2[v35]
                if !isequal(v36,false)
                    v22 .= false
                    for v37 = 1:v24
                        v22[] |= Finch.and(Finch.and(v0[Finch.follow(v37)],v1[v37,v35]),v36)
                    end
                    v20[v35] |= v22[]
                    v23[] += !isequal(v22[],false)
                end
            end
        end
        v21 .= 0
        v21[] := v23[]
        return v3,v4,v5,v6,v7,v20,v1,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v0,v18,v19,v2,v21
    end
end)

# block kernel 65
# arguments: ###frontier#2957_alt#3018_stored#3080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2957_alt#3018_size#3081 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_use_dense#3072 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2957_to_sparse#3082 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_to_sparse#3082, ##frontier#2957_use_dense#3072, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_8f96b1db72914b95b2c9cc6c06cc1703

# block kernel 66
# arguments: ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_use_dense#3072 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3072, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_2c0d4f6720ba4c65901821d86222dc4b

# block kernel 67
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_use_dense#3072 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#6865 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3072, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_32d80a85bfde4c6b9e174b829e458f4d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v21 .= false
        for v34 = 1:v24
            let v35 = v2[v34]
                if !isequal(v35,false)
                    v22 .= false
                    for v36 = 1:v23
                        v22[] |= Finch.and(Finch.and(v0[Finch.follow(v36)],v1[v36,v34]),v35)
                    end
                    if !isequal(v22[],false)
                        v21[v34] |= v22[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v21,v15,v16,v17,v18,v0,v19,v20,v2
    end
end)

# block kernel 68
# arguments: ##frontier#2957_use_dense#3072 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_ac00f5a1c5994d9bb4a745d06a4e0fca

# block kernel 69
# arguments: #frontier_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2962 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2964 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_size#2965 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2967 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2968 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2970 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #push_pull_condition#2970, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_cbee1bec72f6416f9bb96a17312e7a9d

# block kernel 70
# arguments: #frontier_stored#3085 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#3086 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#2982_stored#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2957_alt#3018_size#3084 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_est#3089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_use_dense#3083 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3083, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4d6e93555a464b118d09da84c148b362(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v26,v11,v12,v13,v14,v15,v2,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

# block kernel 71
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2957_alt#3018_nnz_count#3021 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#2957_alt#3018_nnz_count#3021_local#7291 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited, ###frontier#2957_alt#3018_nnz_count#3021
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_63dacfd2d945475db9217761e921f4fc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
        v20 .= false
        for v34 = 1:v23
            let v35 = v0[v34]
                if !isequal(v35,false)
                    for v36 = 1:v25
                        v20[v36] |= Finch.and(Finch.and(v35,v1[v36,v34]),v2[Finch.follow(v36)])
                    end
                end
            end
        end
        v22 .= 0
        for v37 = 1:v25
            v22[] += !isequal(v20[v37],false)
        end
        v21 .= 0
        v21[] := v22[]
        return v3,v4,v5,v6,v7,v20,v8,v9,v10,v11,v12,v13,v14,v15,v2,v16,v1,v0,v17,v18,v19,v21
    end
end)

# block kernel 72
# arguments: ###frontier#2957_alt#3018_stored#3090 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2957_alt#3018_size#3091 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_use_dense#3083 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2957_to_sparse#3092 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_to_sparse#3092, ##frontier#2957_use_dense#3083, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_8f96b1db72914b95b2c9cc6c06cc1703

# block kernel 73
# arguments: ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_use_dense#3083 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3083, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_2c0d4f6720ba4c65901821d86222dc4b

# block kernel 74
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_use_dense#3083 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3083, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_a7d613ee07174cfcbeb1582ece3700c0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v21 .= false
        for v33 = 1:v22
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v24
                        let v36 = v2[Finch.follow(v35)]
                            let v37 = v1[v35,v33]
                                if !isequal(Finch.and(Finch.and(v34,v37),v36),false)
                                    v21[v35] |= Finch.and(Finch.and(v34,v37),v36)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v16,v2,v17,v1,v0,v18,v19,v20
    end
end)

# block kernel 75
# arguments: ##frontier#2957_use_dense#3083 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_ac00f5a1c5994d9bb4a745d06a4e0fca

# block kernel 76
# arguments: ##G_T#2960_size#3095 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#2982_stored#3096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#3097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#3099 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#2957_alt#3018_size#3094 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_est#3100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_use_dense#3093 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3093, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d4a7c5a42e9e47f3a662dbce78335707(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min((max(min(v0[],v1[]),1) * max(min(min(v2[],v3[]),(v4[] / max(max(v2[],v3[]),1))),1)),v5[])
        v27[] := (v26[] > (0.04 * v5[]))
        return v6,v7,v8,v9,v3,v10,v27,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 77
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2957_alt#3018_nnz_count#3021 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#7592 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool), ####frontier#2957_alt#3018_nnz_count#3021_local#7652 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited, ###frontier#2957_alt#3018_nnz_count#3021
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
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_484576538c134756a709401a6ce37347(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v20 .= false
        v23 .= 0
        for v35 = 1:v25
            let v36 = v2[v35]
                if !isequal(v36,false)
                    v22 .= false
                    for v37 = 1:v24
                        v22[] |= Finch.and(Finch.and(v0[Finch.follow(v37)],v1[v37,v35]),v36)
                    end
                    v20[v35] |= v22[]
                    v23[] += !isequal(v22[],false)
                end
            end
        end
        v21 .= 0
        v21[] := v23[]
        return v3,v4,v5,v6,v7,v20,v1,v8,v9,v10,v11,v12,v13,v14,v2,v15,v16,v0,v17,v18,v19,v21
    end
end)

# block kernel 78
# arguments: ###frontier#2957_alt#3018_stored#3101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2957_alt#3018_size#3102 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_use_dense#3093 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2957_to_sparse#3103 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_to_sparse#3103, ##frontier#2957_use_dense#3093, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_8f96b1db72914b95b2c9cc6c06cc1703

# block kernel 79
# arguments: ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_use_dense#3093 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3093, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_2c0d4f6720ba4c65901821d86222dc4b

# block kernel 80
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_use_dense#3093 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#7655 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_use_dense#3093, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_223b9cc8d22e4c34bf0f1c309dab15a1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v21 .= false
        for v34 = 1:v24
            let v35 = v2[v34]
                if !isequal(v35,false)
                    v22 .= false
                    for v36 = 1:v23
                        v22[] |= Finch.and(Finch.and(v0[Finch.follow(v36)],v1[v36,v34]),v35)
                    end
                    if !isequal(v22[],false)
                        v21[v34] |= v22[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v21,v15,v2,v16,v17,v0,v18,v19,v20
    end
end)

# block kernel 81
# arguments: ##frontier#2957_use_dense#3093 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_ac00f5a1c5994d9bb4a745d06a4e0fca

# block kernel 82
# arguments: ##frontier#2957_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2971_size#2976 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#2978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#2975 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #frontier_use_dense#2975, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_419e712f49e64868935442db4475e662(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := min(max(v0[],1),v1[])
        v25[] := (v24[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v25,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 83
# arguments: ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#2971_nnz_count#2974 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#2971_nnz_count#2974_local#8069 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited, ##frontier_alt#2971_nnz_count#2974
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = 1
    Finch.@finch_kernel function kernel_df804ba04383485fa0a635f493d30c0f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v21 .= false
        v23 .= 0
        for v35 = 1:v24
            let v36 = v0[v35]
                v21[v35] <<Finch.initwrite(false)>>= v36
                v23[] += !isequal(v36,false)
            end
        end
        v22 .= 0
        v22[] := v23[]
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13,v21,v14,v15,v16,v17,v18,v19,v20,v22
    end
end)

# block kernel 84
# arguments: ##frontier_alt#2971_stored#2979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2971_size#2980 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2975 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#2981 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #frontier_to_sparse#2981, #frontier_use_dense#2975, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_02d158af535c4bbea5934dec1c4e094c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := (v0[] > (0.04 * v1[]))
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= !(v24[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v25,v24,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 85
# arguments: ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2975 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #frontier_use_dense#2975, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = 1
    Finch.@finch_kernel function kernel_1622ea9c92f34e8890fc0d9efb6eaeac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22 .= false
        for v34 = 1:v23
            let v35 = v0[v34]
                if !isequal(v35,false)
                    v22[v34] <<Finch.initwrite(false)>>= v35
                end
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22,v19,v20,v21
    end
end)

# block kernel 86
# arguments: ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2975 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #frontier_use_dense#2975, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_1622ea9c92f34e8890fc0d9efb6eaeac

# block kernel 87
# arguments: ##frontier#2957_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2971_size#2976 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#2978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#2975 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #frontier_use_dense#2975, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_419e712f49e64868935442db4475e662

# block kernel 88
# arguments: #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#2971_nnz_count#2974 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#2971_nnz_count#2974_local#8372 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited, ##frontier_alt#2971_nnz_count#2974
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = 1
    Finch.@finch_kernel function kernel_5c1cfb5b20d84a76b95b2204ddc9fbbb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v21 .= false
        v23 .= 0
        for v35 = 1:v24
            let v36 = v0[v35]
                v21[v35] <<Finch.initwrite(false)>>= v36
                v23[] += !isequal(v36,false)
            end
        end
        v22 .= 0
        v22[] := v23[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v21,v14,v15,v16,v17,v18,v19,v20,v22
    end
end)

# block kernel 89
# arguments: ##frontier_alt#2971_stored#2979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2971_size#2980 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2975 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#2981 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #frontier_to_sparse#2981, #frontier_use_dense#2975, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
# reuses kernel_02d158af535c4bbea5934dec1c4e094c

# block kernel 90
# arguments: #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2975 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #frontier_use_dense#2975, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = 1
    Finch.@finch_kernel function kernel_877628c14a5446128f19783f640f0563(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22 .= false
        for v34 = 1:v23
            let v35 = v0[v34]
                if !isequal(v35,false)
                    v22[v34] <<Finch.initwrite(false)>>= v35
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v22,v19,v20,v21
    end
end)

# block kernel 91
# arguments: #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2975 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #frontier_use_dense#2975, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = 1
    Finch.@finch_kernel function kernel_335005ba758a411b92e6abc560b93b18(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22 .= false
        for v34 = 1:v23
            let v35 = v0[v34]
                if !isequal(v35,false)
                    v22[v34] <<Finch.initwrite(false)>>= v35
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v18,v22,v19,v20,v21
    end
end)

# block kernel 92
# arguments: #frontier_use_dense#2975 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2973 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #frontier_in_dense#2973, #frontier_use_dense#2975, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_287e63828d7d40c3b4acff2e43a6b12c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v23,v0,v17,v18,v19,v20,v21,v1,v22
    end
end)

# block kernel 93
# arguments: #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2973 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#8614 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #frontier_in_dense#2973, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = Finch.Scalar{false, Bool}(false)
        v25 = 1
    Finch.@finch_kernel function kernel_2b8b12a8d6344ee9b889892854a5b28c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24 .= false
        for v36 = 1:v25
            v24[] |= v0[v36]
        end
        v23 .= false
        v23[] := v24[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v19,v20,v21,v23,v22
    end
end)

# block kernel 94
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2960_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3037 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2960_stored#3098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2957_alt#3018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2960 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2971 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2973 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2982 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#8677 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#2960_stored#2966, ##G_T#2960_stored#3037, ##G_T#2960_stored#3057, ##G_T#2960_stored#3077, ##G_T#2960_stored#3098, ##frontier#2957_alt#3018, ##frontier#2957_in_dense#3020, #G_T#2960, #G_stored#2963, #G_stored#3026, #G_stored#3046, #G_stored#3066, #G_stored#3087, #frontier#2957, #frontier_alt#2971, #frontier_in_dense#2973, #unvisited_alt#2982, #unvisited_in_dense#2984, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = Finch.Scalar{false, Bool}(false)
        v25 = 1
    Finch.@finch_kernel function kernel_da4a65ca5c5a438c8c143772cbba7d75(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24 .= false
        for v36 = 1:v25
            v24[] |= v0[v36]
        end
        v23 .= false
        v23[] := v24[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v0,v20,v21,v23,v22
    end
end)

# block kernel 95
# arguments: #unvisited_in_dense#2984 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2957_in_dense#3020 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_alt#3017 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#2957_in_dense#3020, #unvisited_in_alt#3017, level
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b4cad48e822a4f6393b5e67405d1738f(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))
glam_alloc_5(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))

function bfs(G, source)
    local nG0, frontier, level, unvisited, _unvisited_nnz_count_2985, level_idx, nonempty, __unvisited_nnz_count_2985_local_3126, _init_arg_2958, _frontier_2957, _G_T_2960, _G_stored_2963, __G_T_2960_stored_2966, _init_arg_2972, _frontier_alt_2971, __frontier_alt_2971_nnz_count_2974, _frontier_in_dense_2973, _init_arg_2983, _unvisited_alt_2982, _unvisited_in_dense_2984, _init_arg_3019, __frontier_2957_alt_3018, ___frontier_2957_alt_3018_nnz_count_3021, __frontier_2957_in_dense_3020, _G_stored_3026, __G_T_2960_stored_3037, _G_stored_3046, __G_T_2960_stored_3057, _G_stored_3066, __G_T_2960_stored_3077, _G_stored_3087, __G_T_2960_stored_3098, _level_idx_local_3297, __frontier_alt_2971_size_2988, _unvisited_size_2987, _unvisited_stored_2989, _unvisited_est_2990, _unvisited_use_dense_2986, _unvisited_nnz_delta_3473, __unvisited_nnz_delta_3473_local_3531, _unvisited_stored_2991, _unvisited_size_2992, _unvisited_to_sparse_2993, _unvisited_size_2994, __unvisited_alt_2982_stored_2995, _unvisited_est_2996, __unvisited_nnz_count_2985_local_3816, _unvisited_stored_2997, _unvisited_size_2998, _unvisited_to_sparse_2999, _frontier_stored_2961, _G_size_2962, _unvisited_stored_2964, __G_T_2960_size_2965, _frontier_size_2967, _push_pull_cost_2968, _push_pull_cost_2969, _push_pull_condition_2970, ___frontier_2957_alt_3018_size_3023, __frontier_alt_2971_size_3024, _G_size_3025, _unvisited_stored_3027, __frontier_2957_est_3028, __frontier_2957_use_dense_3022, ____frontier_2957_alt_3018_nnz_count_3021_local_4178, ___frontier_2957_alt_3018_stored_3029, ___frontier_2957_alt_3018_size_3030, __frontier_2957_to_sparse_3031, ___frontier_2957_alt_3018_size_3033, __G_T_2960_size_3034, _unvisited_stored_3035, __frontier_alt_2971_size_3036, __frontier_2957_est_3038, __frontier_2957_use_dense_3032, _short_circuit_4477, ____frontier_2957_alt_3018_nnz_count_3021_local_4537, ___frontier_2957_alt_3018_stored_3039, ___frontier_2957_alt_3018_size_3040, __frontier_2957_to_sparse_3041, _short_circuit_4540, ___frontier_2957_alt_3018_size_3043, __frontier_alt_2971_size_3044, _G_size_3045, __unvisited_alt_2982_stored_3047, __frontier_2957_est_3048, __frontier_2957_use_dense_3042, ____frontier_2957_alt_3018_nnz_count_3021_local_4966, ___frontier_2957_alt_3018_stored_3049, ___frontier_2957_alt_3018_size_3050, __frontier_2957_to_sparse_3051, ___frontier_2957_alt_3018_size_3053, __G_T_2960_size_3054, __unvisited_alt_2982_stored_3055, __frontier_alt_2971_size_3056, __frontier_2957_est_3058, __frontier_2957_use_dense_3052, _short_circuit_5265, ____frontier_2957_alt_3018_nnz_count_3021_local_5325, ___frontier_2957_alt_3018_stored_3059, ___frontier_2957_alt_3018_size_3060, __frontier_2957_to_sparse_3061, _short_circuit_5328, _level_idx_local_3354, _frontier_size_3002, _frontier_stored_3003, _unvisited_size_3001, _frontier_negated_3004, _unvisited_stored_3005, _unvisited_est_3006, _unvisited_use_dense_3000, _unvisited_nnz_delta_5737, __unvisited_nnz_delta_5737_local_5795, _unvisited_stored_3007, _unvisited_size_3008, _unvisited_to_sparse_3009, _unvisited_size_3010, _frontier_negated_3011, __unvisited_alt_2982_stored_3012, _unvisited_est_3013, __unvisited_nnz_count_2985_local_6139, _unvisited_stored_3014, _unvisited_size_3015, _unvisited_to_sparse_3016, ___frontier_2957_alt_3018_size_3063, _frontier_stored_3064, _G_size_3065, _unvisited_stored_3067, __frontier_2957_est_3068, __frontier_2957_use_dense_3062, ____frontier_2957_alt_3018_nnz_count_3021_local_6501, ___frontier_2957_alt_3018_stored_3069, ___frontier_2957_alt_3018_size_3070, __frontier_2957_to_sparse_3071, ___frontier_2957_alt_3018_size_3073, __G_T_2960_size_3074, _unvisited_stored_3075, _frontier_stored_3076, _frontier_size_3078, __frontier_2957_est_3079, __frontier_2957_use_dense_3072, _short_circuit_6802, ____frontier_2957_alt_3018_nnz_count_3021_local_6862, ___frontier_2957_alt_3018_stored_3080, ___frontier_2957_alt_3018_size_3081, __frontier_2957_to_sparse_3082, _short_circuit_6865, ___frontier_2957_alt_3018_size_3084, _frontier_stored_3085, _G_size_3086, __unvisited_alt_2982_stored_3088, __frontier_2957_est_3089, __frontier_2957_use_dense_3083, ____frontier_2957_alt_3018_nnz_count_3021_local_7291, ___frontier_2957_alt_3018_stored_3090, ___frontier_2957_alt_3018_size_3091, __frontier_2957_to_sparse_3092, ___frontier_2957_alt_3018_size_3094, __G_T_2960_size_3095, __unvisited_alt_2982_stored_3096, _frontier_stored_3097, _frontier_size_3099, __frontier_2957_est_3100, __frontier_2957_use_dense_3093, _short_circuit_7592, ____frontier_2957_alt_3018_nnz_count_3021_local_7652, ___frontier_2957_alt_3018_stored_3101, ___frontier_2957_alt_3018_size_3102, __frontier_2957_to_sparse_3103, _short_circuit_7655, __frontier_alt_2971_size_2976, __frontier_2957_stored_2977, _frontier_est_2978, _frontier_use_dense_2975, ___frontier_alt_2971_nnz_count_2974_local_8069, __frontier_alt_2971_stored_2979, __frontier_alt_2971_size_2980, _frontier_to_sparse_2981, ___frontier_alt_2971_nnz_count_2974_local_8372, _nonempty_local_8614, _nonempty_local_8677, _unvisited_in_alt_3017
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(nG0[])), Finch.PlusOneVector(Int64[])))
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(nG0[]))), Int(nG0[])))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _unvisited_nnz_count_2985 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_2985 = glam_release!(_unvisited_nnz_count_2985, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _unvisited_nnz_count_2985 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    __unvisited_nnz_count_2985_local_3126 = Finch.Scalar{0, Int64}(0)
    (G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_2985, ) = kernel_41116f92d35640969420db5379b7223c(frontier, source, unvisited, G, level, level_idx, nonempty, _unvisited_nnz_count_2985, __unvisited_nnz_count_2985_local_3126, finch_size(unvisited, 0))
    __unvisited_nnz_count_2985_local_3126 = glam_release!(__unvisited_nnz_count_2985_local_3126, glam_args)
    _init_arg_2958 = glam_size(frontier, 0)
    _frontier_2957 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2958[]))), Int(_init_arg_2958[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2958[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2958 = glam_release!(_init_arg_2958, glam_args)
    _G_T_2960 = glam_transpose(G, (1, 0,))
    _G_stored_2963 = glam_dimension_size(G, 1)
    __G_T_2960_stored_2966 = glam_dimension_size(_G_T_2960, 1)
    _init_arg_2972 = glam_size(frontier, 0)
    _frontier_alt_2971 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2972[]))), Int(_init_arg_2972[])))
    _init_arg_2972 = glam_release!(_init_arg_2972, glam_args)
    __frontier_alt_2971_nnz_count_2974 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_2973 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_2960_stored_2966, _G_T_2960, _G_stored_2963, _frontier_2957, _frontier_alt_2971, _frontier_in_dense_2973, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_44c7e927141a4ab9ac1a1888f904448e(__G_T_2960_stored_2966, _G_T_2960, _G_stored_2963, _frontier_2957, _frontier_alt_2971, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_2973)
    _init_arg_2983 = glam_size(unvisited, 0)
    _unvisited_alt_2982 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2983[]))), Int(_init_arg_2983[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2983[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2983 = glam_release!(_init_arg_2983, glam_args)
    _unvisited_in_dense_2984 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_2960_stored_2966, _G_T_2960, _G_stored_2963, _frontier_2957, _frontier_alt_2971, _frontier_in_dense_2973, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_46c6b3aaa5b146f2ae15d2f558b04418(__G_T_2960_stored_2966, _G_T_2960, _G_stored_2963, _frontier_2957, _frontier_alt_2971, _frontier_in_dense_2973, _unvisited_alt_2982, G, frontier, level, level_idx, nonempty, unvisited, _unvisited_in_dense_2984)
    _init_arg_3019 = glam_size(_frontier_2957, 0)
    __frontier_2957_alt_3018 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_3019[]))), Int(_init_arg_3019[])))
    _init_arg_3019 = glam_release!(_init_arg_3019, glam_args)
    ___frontier_2957_alt_3018_nnz_count_3021 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_2957_in_dense_3020 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_2960_stored_2966, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _frontier_2957, _frontier_alt_2971, _frontier_in_dense_2973, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_324cab3f28dc484eab0ebb7a6e7aef57(__G_T_2960_stored_2966, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _frontier_2957, _frontier_alt_2971, _frontier_in_dense_2973, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, nonempty, unvisited, __frontier_2957_in_dense_3020)
    _G_stored_3026 = glam_dimension_size(G, 1)
    __G_T_2960_stored_3037 = glam_dimension_size(_G_T_2960, 1)
    _G_stored_3046 = glam_dimension_size(G, 1)
    __G_T_2960_stored_3057 = glam_dimension_size(_G_T_2960, 1)
    _G_stored_3066 = glam_dimension_size(G, 1)
    __G_T_2960_stored_3077 = glam_dimension_size(_G_T_2960, 1)
    _G_stored_3087 = glam_dimension_size(G, 1)
    __G_T_2960_stored_3098 = glam_dimension_size(_G_T_2960, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_2957_in_dense_3020 = glam_release!(__frontier_2957_in_dense_3020, glam_args)
        if _frontier_in_dense_2973[]
            _frontier_in_dense_2973 = glam_release!(_frontier_in_dense_2973, glam_args)
            _level_idx_local_3297 = Finch.Scalar{0, Int64}(0)
            (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_dfcb59f990f94bb88985c7a215557446(level, _frontier_alt_2971, level_idx, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, unvisited, _level_idx_local_3297, finch_size(level, 0))
            _level_idx_local_3297 = glam_release!(_level_idx_local_3297, glam_args)
            __frontier_alt_2971_size_2988 = glam_size(_frontier_alt_2971, 0)
            if _unvisited_in_dense_2984[]
                _unvisited_in_dense_2984 = glam_release!(_unvisited_in_dense_2984, glam_args)
                _unvisited_size_2987 = glam_size(unvisited, 0)
                _unvisited_stored_2989 = glam_nnz(unvisited, _unvisited_nnz_count_2985, 0)
                _unvisited_est_2990 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2986 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_use_dense_2986, G, frontier, level, level_idx, unvisited, ) = kernel_96a99472e3784cbf91477042f7a8fc51(_unvisited_stored_2989, __frontier_alt_2971_size_2988, _unvisited_size_2987, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, G, frontier, level, level_idx, unvisited, _unvisited_est_2990, _unvisited_use_dense_2986)
                __frontier_alt_2971_size_2988 = glam_release!(__frontier_alt_2971_size_2988, glam_args)
                _unvisited_est_2990 = glam_release!(_unvisited_est_2990, glam_args)
                _unvisited_size_2987 = glam_release!(_unvisited_size_2987, glam_args)
                _unvisited_stored_2989 = glam_release!(_unvisited_stored_2989, glam_args)
                if _unvisited_use_dense_2986[]
                    _unvisited_nnz_delta_3473 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __unvisited_nnz_delta_3473_local_3531 = Finch.Scalar{0, Int64}(0)
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2985, ) = kernel_df6d18c11a32486e8f929b42b1761cfb(unvisited, _frontier_alt_2971, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _unvisited_alt_2982, G, frontier, level, level_idx, _unvisited_nnz_count_2985, _unvisited_nnz_delta_3473, __unvisited_nnz_delta_3473_local_3531, finch_size(unvisited, 0))
                    __unvisited_nnz_delta_3473_local_3531 = glam_release!(__unvisited_nnz_delta_3473_local_3531, glam_args)
                    _unvisited_nnz_delta_3473 = glam_release!(_unvisited_nnz_delta_3473, glam_args)
                    _unvisited_use_dense_2986 = glam_release!(_unvisited_use_dense_2986, glam_args)
                    _unvisited_stored_2991 = glam_nnz(unvisited, _unvisited_nnz_count_2985, 0)
                    _unvisited_size_2992 = glam_size(unvisited, 0)
                    _unvisited_use_dense_2986 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2993 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_to_sparse_2993, _unvisited_use_dense_2986, G, frontier, level, level_idx, unvisited, ) = kernel_38dc7f09eddb4216b7b9e6f837dc120d(_unvisited_stored_2991, _unvisited_size_2992, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_2986, _unvisited_to_sparse_2993)
                    _unvisited_size_2992 = glam_release!(_unvisited_size_2992, glam_args)
                    _unvisited_stored_2991 = glam_release!(_unvisited_stored_2991, glam_args)
                    if _unvisited_to_sparse_2993[]
                        _unvisited_to_sparse_2993 = glam_release!(_unvisited_to_sparse_2993, glam_args)
                        _unvisited_alt_2982 = glam_release!(_unvisited_alt_2982, glam_args)
                        _unvisited_alt_2982 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_use_dense_2986, G, frontier, level, level_idx, unvisited, ) = kernel_6ae953008ed44a278ffd24c12884c533(unvisited, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_use_dense_2986, G, frontier, level, level_idx, _unvisited_alt_2982, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2993 = glam_release!(_unvisited_to_sparse_2993, glam_args)
                    end
                else
                    _unvisited_alt_2982 = glam_release!(_unvisited_alt_2982, glam_args)
                    _unvisited_alt_2982 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_use_dense_2986, G, frontier, level, level_idx, unvisited, ) = kernel_4328a6a6d54d4c82b3d870386df0df6e(unvisited, _frontier_alt_2971, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _unvisited_use_dense_2986, G, frontier, level, level_idx, _unvisited_alt_2982, finch_size(unvisited, 0))
                end
            else
                _unvisited_in_dense_2984 = glam_release!(_unvisited_in_dense_2984, glam_args)
                _unvisited_size_2994 = glam_size(unvisited, 0)
                __unvisited_alt_2982_stored_2995 = glam_dimension_size(_unvisited_alt_2982, 0)
                _unvisited_est_2996 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2986 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_use_dense_2986, G, frontier, level, level_idx, unvisited, ) = kernel_96a99472e3784cbf91477042f7a8fc51(__unvisited_alt_2982_stored_2995, __frontier_alt_2971_size_2988, _unvisited_size_2994, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, G, frontier, level, level_idx, unvisited, _unvisited_est_2996, _unvisited_use_dense_2986)
                __frontier_alt_2971_size_2988 = glam_release!(__frontier_alt_2971_size_2988, glam_args)
                __unvisited_alt_2982_stored_2995 = glam_release!(__unvisited_alt_2982_stored_2995, glam_args)
                _unvisited_est_2996 = glam_release!(_unvisited_est_2996, glam_args)
                _unvisited_size_2994 = glam_release!(_unvisited_size_2994, glam_args)
                if _unvisited_use_dense_2986[]
                    _unvisited_nnz_count_2985 = glam_release!(_unvisited_nnz_count_2985, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_unvisited_alt_2982, 0), ))
                    _unvisited_nnz_count_2985 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __unvisited_nnz_count_2985_local_3816 = Finch.Scalar{0, Int64}(0)
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2985, ) = kernel_a2b11615925e485d94666ece9ef7777e(_unvisited_alt_2982, _frontier_alt_2971, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2985, __unvisited_nnz_count_2985_local_3816, finch_size(_unvisited_alt_2982, 0))
                    __unvisited_nnz_count_2985_local_3816 = glam_release!(__unvisited_nnz_count_2985_local_3816, glam_args)
                    _unvisited_use_dense_2986 = glam_release!(_unvisited_use_dense_2986, glam_args)
                    _unvisited_stored_2997 = glam_nnz(unvisited, _unvisited_nnz_count_2985, 0)
                    _unvisited_size_2998 = glam_size(unvisited, 0)
                    _unvisited_use_dense_2986 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2999 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_to_sparse_2999, _unvisited_use_dense_2986, G, frontier, level, level_idx, unvisited, ) = kernel_38dc7f09eddb4216b7b9e6f837dc120d(_unvisited_stored_2997, _unvisited_size_2998, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_2986, _unvisited_to_sparse_2999)
                    _unvisited_size_2998 = glam_release!(_unvisited_size_2998, glam_args)
                    _unvisited_stored_2997 = glam_release!(_unvisited_stored_2997, glam_args)
                    if _unvisited_to_sparse_2999[]
                        _unvisited_to_sparse_2999 = glam_release!(_unvisited_to_sparse_2999, glam_args)
                        _unvisited_alt_2982 = glam_release!(_unvisited_alt_2982, glam_args)
                        _unvisited_alt_2982 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_use_dense_2986, G, frontier, level, level_idx, unvisited, ) = kernel_6ae953008ed44a278ffd24c12884c533(unvisited, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_use_dense_2986, G, frontier, level, level_idx, _unvisited_alt_2982, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2999 = glam_release!(_unvisited_to_sparse_2999, glam_args)
                    end
                else
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_use_dense_2986, G, frontier, level, level_idx, unvisited, ) = kernel_ca06dc291c114cd0b8155eb3313c7df0(_unvisited_alt_2982, _frontier_alt_2971, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _unvisited_use_dense_2986, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_2982, 0))
                end
            end
            _unvisited_in_dense_2984 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, _unvisited_use_dense_2986, G, frontier, level, level_idx, unvisited, ) = kernel_9a6bf1689b8d439192d80151576dcc73(_unvisited_use_dense_2986, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_2984)
            _frontier_stored_2961 = glam_nnz(_frontier_alt_2971, __frontier_alt_2971_nnz_count_2974, 0)
            _G_size_2962 = glam_size(G, 0)
            if _unvisited_use_dense_2986[]
                _unvisited_use_dense_2986 = glam_release!(_unvisited_use_dense_2986, glam_args)
                _unvisited_stored_2964 = glam_nnz(unvisited, _unvisited_nnz_count_2985, 0)
                __G_T_2960_size_2965 = glam_size(_G_T_2960, 0)
                _frontier_size_2967 = glam_size(_frontier_alt_2971, 0)
                _push_pull_cost_2968 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2969 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2970 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _push_pull_condition_2970, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_cbee1bec72f6416f9bb96a17312e7a9d(_frontier_stored_2961, _G_size_2962, _G_stored_2963, _unvisited_stored_2964, __G_T_2960_size_2965, __G_T_2960_stored_2966, _frontier_size_2967, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _push_pull_cost_2968, _push_pull_cost_2969, _push_pull_condition_2970)
                __G_T_2960_size_2965 = glam_release!(__G_T_2960_size_2965, glam_args)
                _G_size_2962 = glam_release!(_G_size_2962, glam_args)
                _frontier_size_2967 = glam_release!(_frontier_size_2967, glam_args)
                _frontier_stored_2961 = glam_release!(_frontier_stored_2961, glam_args)
                _push_pull_cost_2968 = glam_release!(_push_pull_cost_2968, glam_args)
                _push_pull_cost_2969 = glam_release!(_push_pull_cost_2969, glam_args)
                _unvisited_stored_2964 = glam_release!(_unvisited_stored_2964, glam_args)
                if _push_pull_condition_2970[]
                    _push_pull_condition_2970 = glam_release!(_push_pull_condition_2970, glam_args)
                    ___frontier_2957_alt_3018_size_3023 = glam_size(__frontier_2957_alt_3018, 0)
                    __frontier_alt_2971_size_3024 = glam_size(_frontier_alt_2971, 0)
                    _G_size_3025 = glam_size(G, 0)
                    _unvisited_stored_3027 = glam_nnz(unvisited, _unvisited_nnz_count_2985, 0)
                    __frontier_2957_est_3028 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2957_use_dense_3022 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3022, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_23939441963749f38686fb7ed02087dd(__frontier_alt_2971_size_3024, _G_size_3025, _G_stored_3026, _unvisited_stored_3027, ___frontier_2957_alt_3018_size_3023, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_est_3028, __frontier_2957_use_dense_3022)
                    ___frontier_2957_alt_3018_size_3023 = glam_release!(___frontier_2957_alt_3018_size_3023, glam_args)
                    __frontier_2957_est_3028 = glam_release!(__frontier_2957_est_3028, glam_args)
                    __frontier_alt_2971_size_3024 = glam_release!(__frontier_alt_2971_size_3024, glam_args)
                    _G_size_3025 = glam_release!(_G_size_3025, glam_args)
                    _unvisited_stored_3027 = glam_release!(_unvisited_stored_3027, glam_args)
                    if __frontier_2957_use_dense_3022[]
                        ___frontier_2957_alt_3018_nnz_count_3021 = glam_release!(___frontier_2957_alt_3018_nnz_count_3021, glam_args)
                        __frontier_2957_alt_3018 = glam_release!(__frontier_2957_alt_3018, glam_args)
                        __frontier_2957_alt_3018 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2957_alt_3018_nnz_count_3021 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        ____frontier_2957_alt_3018_nnz_count_3021_local_4178 = Finch.Scalar{0, Int64}(0)
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ___frontier_2957_alt_3018_nnz_count_3021, ) = kernel_2213d276b7c6459c987bed4b4b38b5fa(_frontier_alt_2971, G, unvisited, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _unvisited_alt_2982, _unvisited_in_dense_2984, frontier, level, level_idx, __frontier_2957_alt_3018, ___frontier_2957_alt_3018_nnz_count_3021, ____frontier_2957_alt_3018_nnz_count_3021_local_4178, finch_size(_frontier_alt_2971, 0), finch_size(G, 1))
                        ____frontier_2957_alt_3018_nnz_count_3021_local_4178 = glam_release!(____frontier_2957_alt_3018_nnz_count_3021_local_4178, glam_args)
                        __frontier_2957_use_dense_3022 = glam_release!(__frontier_2957_use_dense_3022, glam_args)
                        ___frontier_2957_alt_3018_stored_3029 = glam_nnz(__frontier_2957_alt_3018, ___frontier_2957_alt_3018_nnz_count_3021, 0)
                        ___frontier_2957_alt_3018_size_3030 = glam_size(__frontier_2957_alt_3018, 0)
                        __frontier_2957_use_dense_3022 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2957_to_sparse_3031 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_to_sparse_3031, __frontier_2957_use_dense_3022, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_8f96b1db72914b95b2c9cc6c06cc1703(___frontier_2957_alt_3018_stored_3029, ___frontier_2957_alt_3018_size_3030, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_use_dense_3022, __frontier_2957_to_sparse_3031)
                        ___frontier_2957_alt_3018_size_3030 = glam_release!(___frontier_2957_alt_3018_size_3030, glam_args)
                        ___frontier_2957_alt_3018_stored_3029 = glam_release!(___frontier_2957_alt_3018_stored_3029, glam_args)
                        if __frontier_2957_to_sparse_3031[]
                            __frontier_2957_to_sparse_3031 = glam_release!(__frontier_2957_to_sparse_3031, glam_args)
                            _frontier_2957 = glam_release!(_frontier_2957, glam_args)
                            _frontier_2957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2957_alt_3018, 0), ))
                            (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3022, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_2c0d4f6720ba4c65901821d86222dc4b(__frontier_2957_alt_3018, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_use_dense_3022, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _frontier_2957, finch_size(__frontier_2957_alt_3018, 0))
                        else
                            __frontier_2957_to_sparse_3031 = glam_release!(__frontier_2957_to_sparse_3031, glam_args)
                        end
                    else
                        _frontier_2957 = glam_release!(_frontier_2957, glam_args)
                        _frontier_2957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3022, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_ce50c532c98746568b82ed092a03aa19(_frontier_alt_2971, G, unvisited, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3022, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _unvisited_alt_2982, _unvisited_in_dense_2984, frontier, level, level_idx, _frontier_2957, finch_size(_frontier_alt_2971, 0), finch_size(G, 1))
                    end
                    __frontier_2957_in_dense_3020 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_ac00f5a1c5994d9bb4a745d06a4e0fca(__frontier_2957_use_dense_3022, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_in_dense_3020)
                    __frontier_2957_use_dense_3022 = glam_release!(__frontier_2957_use_dense_3022, glam_args)
                else
                    _push_pull_condition_2970 = glam_release!(_push_pull_condition_2970, glam_args)
                    ___frontier_2957_alt_3018_size_3033 = glam_size(__frontier_2957_alt_3018, 0)
                    __G_T_2960_size_3034 = glam_size(_G_T_2960, 0)
                    _unvisited_stored_3035 = glam_nnz(unvisited, _unvisited_nnz_count_2985, 0)
                    __frontier_alt_2971_size_3036 = glam_size(_frontier_alt_2971, 0)
                    __frontier_2957_est_3038 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2957_use_dense_3032 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3032, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_6398ac7cd153465a802a7037cdd5c6ac(__G_T_2960_size_3034, _unvisited_stored_3035, __frontier_alt_2971_size_3036, __G_T_2960_stored_3037, ___frontier_2957_alt_3018_size_3033, __G_T_2960_stored_2966, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_est_3038, __frontier_2957_use_dense_3032)
                    ___frontier_2957_alt_3018_size_3033 = glam_release!(___frontier_2957_alt_3018_size_3033, glam_args)
                    __G_T_2960_size_3034 = glam_release!(__G_T_2960_size_3034, glam_args)
                    __frontier_2957_est_3038 = glam_release!(__frontier_2957_est_3038, glam_args)
                    __frontier_alt_2971_size_3036 = glam_release!(__frontier_alt_2971_size_3036, glam_args)
                    _unvisited_stored_3035 = glam_release!(_unvisited_stored_3035, glam_args)
                    if __frontier_2957_use_dense_3032[]
                        ___frontier_2957_alt_3018_nnz_count_3021 = glam_release!(___frontier_2957_alt_3018_nnz_count_3021, glam_args)
                        __frontier_2957_alt_3018 = glam_release!(__frontier_2957_alt_3018, glam_args)
                        __frontier_2957_alt_3018 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2960, 0), ))
                        ___frontier_2957_alt_3018_nnz_count_3021 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_4477 = Finch.ShortCircuitScalar{false, Bool}()
                        ____frontier_2957_alt_3018_nnz_count_3021_local_4537 = Finch.Scalar{0, Int64}(0)
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ___frontier_2957_alt_3018_nnz_count_3021, ) = kernel_dbec581302824606a2e685a07bb21e11(_frontier_alt_2971, _G_T_2960, unvisited, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, __frontier_2957_alt_3018, ___frontier_2957_alt_3018_nnz_count_3021, _short_circuit_4477, ____frontier_2957_alt_3018_nnz_count_3021_local_4537, finch_size(_frontier_alt_2971, 0), finch_size(_G_T_2960, 0))
                        ____frontier_2957_alt_3018_nnz_count_3021_local_4537 = glam_release!(____frontier_2957_alt_3018_nnz_count_3021_local_4537, glam_args)
                        __frontier_2957_use_dense_3032 = glam_release!(__frontier_2957_use_dense_3032, glam_args)
                        _short_circuit_4477 = glam_release!(_short_circuit_4477, glam_args)
                        ___frontier_2957_alt_3018_stored_3039 = glam_nnz(__frontier_2957_alt_3018, ___frontier_2957_alt_3018_nnz_count_3021, 0)
                        ___frontier_2957_alt_3018_size_3040 = glam_size(__frontier_2957_alt_3018, 0)
                        __frontier_2957_use_dense_3032 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2957_to_sparse_3041 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_to_sparse_3041, __frontier_2957_use_dense_3032, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_8f96b1db72914b95b2c9cc6c06cc1703(___frontier_2957_alt_3018_stored_3039, ___frontier_2957_alt_3018_size_3040, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_use_dense_3032, __frontier_2957_to_sparse_3041)
                        ___frontier_2957_alt_3018_size_3040 = glam_release!(___frontier_2957_alt_3018_size_3040, glam_args)
                        ___frontier_2957_alt_3018_stored_3039 = glam_release!(___frontier_2957_alt_3018_stored_3039, glam_args)
                        if __frontier_2957_to_sparse_3041[]
                            __frontier_2957_to_sparse_3041 = glam_release!(__frontier_2957_to_sparse_3041, glam_args)
                            _frontier_2957 = glam_release!(_frontier_2957, glam_args)
                            _frontier_2957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2957_alt_3018, 0), ))
                            (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3032, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_2c0d4f6720ba4c65901821d86222dc4b(__frontier_2957_alt_3018, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_use_dense_3032, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _frontier_2957, finch_size(__frontier_2957_alt_3018, 0))
                        else
                            __frontier_2957_to_sparse_3041 = glam_release!(__frontier_2957_to_sparse_3041, glam_args)
                        end
                    else
                        _frontier_2957 = glam_release!(_frontier_2957, glam_args)
                        _frontier_2957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2960, 0), ))
                        _short_circuit_4540 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3032, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_e48223146db34296976ad9a50f03b812(_frontier_alt_2971, _G_T_2960, unvisited, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3032, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, _frontier_2957, _short_circuit_4540, finch_size(_frontier_alt_2971, 0), finch_size(_G_T_2960, 0))
                        _short_circuit_4540 = glam_release!(_short_circuit_4540, glam_args)
                    end
                    __frontier_2957_in_dense_3020 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_ac00f5a1c5994d9bb4a745d06a4e0fca(__frontier_2957_use_dense_3032, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_in_dense_3020)
                    __frontier_2957_use_dense_3032 = glam_release!(__frontier_2957_use_dense_3032, glam_args)
                end
            else
                _unvisited_use_dense_2986 = glam_release!(_unvisited_use_dense_2986, glam_args)
                _unvisited_stored_2964 = glam_dimension_size(_unvisited_alt_2982, 0)
                __G_T_2960_size_2965 = glam_size(_G_T_2960, 0)
                _frontier_size_2967 = glam_size(_frontier_alt_2971, 0)
                _push_pull_cost_2968 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2969 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2970 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _push_pull_condition_2970, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_cbee1bec72f6416f9bb96a17312e7a9d(_frontier_stored_2961, _G_size_2962, _G_stored_2963, _unvisited_stored_2964, __G_T_2960_size_2965, __G_T_2960_stored_2966, _frontier_size_2967, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _push_pull_cost_2968, _push_pull_cost_2969, _push_pull_condition_2970)
                __G_T_2960_size_2965 = glam_release!(__G_T_2960_size_2965, glam_args)
                _G_size_2962 = glam_release!(_G_size_2962, glam_args)
                _frontier_size_2967 = glam_release!(_frontier_size_2967, glam_args)
                _frontier_stored_2961 = glam_release!(_frontier_stored_2961, glam_args)
                _push_pull_cost_2968 = glam_release!(_push_pull_cost_2968, glam_args)
                _push_pull_cost_2969 = glam_release!(_push_pull_cost_2969, glam_args)
                _unvisited_stored_2964 = glam_release!(_unvisited_stored_2964, glam_args)
                if _push_pull_condition_2970[]
                    _push_pull_condition_2970 = glam_release!(_push_pull_condition_2970, glam_args)
                    ___frontier_2957_alt_3018_size_3043 = glam_size(__frontier_2957_alt_3018, 0)
                    __frontier_alt_2971_size_3044 = glam_size(_frontier_alt_2971, 0)
                    _G_size_3045 = glam_size(G, 0)
                    __unvisited_alt_2982_stored_3047 = glam_dimension_size(_unvisited_alt_2982, 0)
                    __frontier_2957_est_3048 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2957_use_dense_3042 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3042, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_6bcb2890c30c46c8afb265a6de065748(__frontier_alt_2971_size_3044, _G_size_3045, _G_stored_3046, __unvisited_alt_2982_stored_3047, ___frontier_2957_alt_3018_size_3043, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_est_3048, __frontier_2957_use_dense_3042)
                    ___frontier_2957_alt_3018_size_3043 = glam_release!(___frontier_2957_alt_3018_size_3043, glam_args)
                    __frontier_2957_est_3048 = glam_release!(__frontier_2957_est_3048, glam_args)
                    __frontier_alt_2971_size_3044 = glam_release!(__frontier_alt_2971_size_3044, glam_args)
                    __unvisited_alt_2982_stored_3047 = glam_release!(__unvisited_alt_2982_stored_3047, glam_args)
                    _G_size_3045 = glam_release!(_G_size_3045, glam_args)
                    if __frontier_2957_use_dense_3042[]
                        ___frontier_2957_alt_3018_nnz_count_3021 = glam_release!(___frontier_2957_alt_3018_nnz_count_3021, glam_args)
                        __frontier_2957_alt_3018 = glam_release!(__frontier_2957_alt_3018, glam_args)
                        __frontier_2957_alt_3018 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2957_alt_3018_nnz_count_3021 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        ____frontier_2957_alt_3018_nnz_count_3021_local_4966 = Finch.Scalar{0, Int64}(0)
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ___frontier_2957_alt_3018_nnz_count_3021, ) = kernel_45673c3f67584e9f97bd8205fc90037f(_frontier_alt_2971, G, _unvisited_alt_2982, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _unvisited_in_dense_2984, frontier, level, level_idx, unvisited, __frontier_2957_alt_3018, ___frontier_2957_alt_3018_nnz_count_3021, ____frontier_2957_alt_3018_nnz_count_3021_local_4966, finch_size(_frontier_alt_2971, 0), finch_size(G, 1))
                        ____frontier_2957_alt_3018_nnz_count_3021_local_4966 = glam_release!(____frontier_2957_alt_3018_nnz_count_3021_local_4966, glam_args)
                        __frontier_2957_use_dense_3042 = glam_release!(__frontier_2957_use_dense_3042, glam_args)
                        ___frontier_2957_alt_3018_stored_3049 = glam_nnz(__frontier_2957_alt_3018, ___frontier_2957_alt_3018_nnz_count_3021, 0)
                        ___frontier_2957_alt_3018_size_3050 = glam_size(__frontier_2957_alt_3018, 0)
                        __frontier_2957_use_dense_3042 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2957_to_sparse_3051 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_to_sparse_3051, __frontier_2957_use_dense_3042, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_8f96b1db72914b95b2c9cc6c06cc1703(___frontier_2957_alt_3018_stored_3049, ___frontier_2957_alt_3018_size_3050, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_use_dense_3042, __frontier_2957_to_sparse_3051)
                        ___frontier_2957_alt_3018_size_3050 = glam_release!(___frontier_2957_alt_3018_size_3050, glam_args)
                        ___frontier_2957_alt_3018_stored_3049 = glam_release!(___frontier_2957_alt_3018_stored_3049, glam_args)
                        if __frontier_2957_to_sparse_3051[]
                            __frontier_2957_to_sparse_3051 = glam_release!(__frontier_2957_to_sparse_3051, glam_args)
                            _frontier_2957 = glam_release!(_frontier_2957, glam_args)
                            _frontier_2957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2957_alt_3018, 0), ))
                            (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3042, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_2c0d4f6720ba4c65901821d86222dc4b(__frontier_2957_alt_3018, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_use_dense_3042, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _frontier_2957, finch_size(__frontier_2957_alt_3018, 0))
                        else
                            __frontier_2957_to_sparse_3051 = glam_release!(__frontier_2957_to_sparse_3051, glam_args)
                        end
                    else
                        _frontier_2957 = glam_release!(_frontier_2957, glam_args)
                        _frontier_2957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3042, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_71e0811d8044484ca69851f5682a6ef8(_frontier_alt_2971, G, _unvisited_alt_2982, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3042, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _unvisited_in_dense_2984, frontier, level, level_idx, unvisited, _frontier_2957, finch_size(_frontier_alt_2971, 0), finch_size(G, 1))
                    end
                    __frontier_2957_in_dense_3020 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_ac00f5a1c5994d9bb4a745d06a4e0fca(__frontier_2957_use_dense_3042, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_in_dense_3020)
                    __frontier_2957_use_dense_3042 = glam_release!(__frontier_2957_use_dense_3042, glam_args)
                else
                    _push_pull_condition_2970 = glam_release!(_push_pull_condition_2970, glam_args)
                    ___frontier_2957_alt_3018_size_3053 = glam_size(__frontier_2957_alt_3018, 0)
                    __G_T_2960_size_3054 = glam_size(_G_T_2960, 0)
                    __unvisited_alt_2982_stored_3055 = glam_dimension_size(_unvisited_alt_2982, 0)
                    __frontier_alt_2971_size_3056 = glam_size(_frontier_alt_2971, 0)
                    __frontier_2957_est_3058 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2957_use_dense_3052 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3052, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_de7dff445ff44bde885b9c707994fd92(__G_T_2960_size_3054, __unvisited_alt_2982_stored_3055, __frontier_alt_2971_size_3056, __G_T_2960_stored_3057, ___frontier_2957_alt_3018_size_3053, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_est_3058, __frontier_2957_use_dense_3052)
                    ___frontier_2957_alt_3018_size_3053 = glam_release!(___frontier_2957_alt_3018_size_3053, glam_args)
                    __G_T_2960_size_3054 = glam_release!(__G_T_2960_size_3054, glam_args)
                    __frontier_2957_est_3058 = glam_release!(__frontier_2957_est_3058, glam_args)
                    __frontier_alt_2971_size_3056 = glam_release!(__frontier_alt_2971_size_3056, glam_args)
                    __unvisited_alt_2982_stored_3055 = glam_release!(__unvisited_alt_2982_stored_3055, glam_args)
                    if __frontier_2957_use_dense_3052[]
                        ___frontier_2957_alt_3018_nnz_count_3021 = glam_release!(___frontier_2957_alt_3018_nnz_count_3021, glam_args)
                        __frontier_2957_alt_3018 = glam_release!(__frontier_2957_alt_3018, glam_args)
                        __frontier_2957_alt_3018 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2960, 0), ))
                        ___frontier_2957_alt_3018_nnz_count_3021 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_5265 = Finch.ShortCircuitScalar{false, Bool}()
                        ____frontier_2957_alt_3018_nnz_count_3021_local_5325 = Finch.Scalar{0, Int64}(0)
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ___frontier_2957_alt_3018_nnz_count_3021, ) = kernel_82cde8e948c648bc9dac71148748a845(_frontier_alt_2971, _G_T_2960, _unvisited_alt_2982, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_alt_3018, ___frontier_2957_alt_3018_nnz_count_3021, _short_circuit_5265, ____frontier_2957_alt_3018_nnz_count_3021_local_5325, finch_size(_frontier_alt_2971, 0), finch_size(_G_T_2960, 0))
                        ____frontier_2957_alt_3018_nnz_count_3021_local_5325 = glam_release!(____frontier_2957_alt_3018_nnz_count_3021_local_5325, glam_args)
                        __frontier_2957_use_dense_3052 = glam_release!(__frontier_2957_use_dense_3052, glam_args)
                        _short_circuit_5265 = glam_release!(_short_circuit_5265, glam_args)
                        ___frontier_2957_alt_3018_stored_3059 = glam_nnz(__frontier_2957_alt_3018, ___frontier_2957_alt_3018_nnz_count_3021, 0)
                        ___frontier_2957_alt_3018_size_3060 = glam_size(__frontier_2957_alt_3018, 0)
                        __frontier_2957_use_dense_3052 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2957_to_sparse_3061 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_to_sparse_3061, __frontier_2957_use_dense_3052, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_8f96b1db72914b95b2c9cc6c06cc1703(___frontier_2957_alt_3018_stored_3059, ___frontier_2957_alt_3018_size_3060, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_use_dense_3052, __frontier_2957_to_sparse_3061)
                        ___frontier_2957_alt_3018_size_3060 = glam_release!(___frontier_2957_alt_3018_size_3060, glam_args)
                        ___frontier_2957_alt_3018_stored_3059 = glam_release!(___frontier_2957_alt_3018_stored_3059, glam_args)
                        if __frontier_2957_to_sparse_3061[]
                            __frontier_2957_to_sparse_3061 = glam_release!(__frontier_2957_to_sparse_3061, glam_args)
                            _frontier_2957 = glam_release!(_frontier_2957, glam_args)
                            _frontier_2957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2957_alt_3018, 0), ))
                            (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3052, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_2c0d4f6720ba4c65901821d86222dc4b(__frontier_2957_alt_3018, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_use_dense_3052, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _frontier_2957, finch_size(__frontier_2957_alt_3018, 0))
                        else
                            __frontier_2957_to_sparse_3061 = glam_release!(__frontier_2957_to_sparse_3061, glam_args)
                        end
                    else
                        _frontier_2957 = glam_release!(_frontier_2957, glam_args)
                        _frontier_2957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2960, 0), ))
                        _short_circuit_5328 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3052, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_12d9d5328165422f9535ac4b9be63272(_frontier_alt_2971, _G_T_2960, _unvisited_alt_2982, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3052, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _frontier_2957, _short_circuit_5328, finch_size(_frontier_alt_2971, 0), finch_size(_G_T_2960, 0))
                        _short_circuit_5328 = glam_release!(_short_circuit_5328, glam_args)
                    end
                    __frontier_2957_in_dense_3020 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_ac00f5a1c5994d9bb4a745d06a4e0fca(__frontier_2957_use_dense_3052, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_in_dense_3020)
                    __frontier_2957_use_dense_3052 = glam_release!(__frontier_2957_use_dense_3052, glam_args)
                end
            end
        else
            _frontier_in_dense_2973 = glam_release!(_frontier_in_dense_2973, glam_args)
            _level_idx_local_3354 = Finch.Scalar{0, Int64}(0)
            (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_b049d9f8b05d4eb9a9f4d8084984e4ea(level, frontier, level_idx, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, unvisited, _level_idx_local_3354, finch_size(level, 0))
            _level_idx_local_3354 = glam_release!(_level_idx_local_3354, glam_args)
            _frontier_size_3002 = glam_size(frontier, 0)
            _frontier_stored_3003 = glam_dimension_size(frontier, 0)
            if _unvisited_in_dense_2984[]
                _unvisited_in_dense_2984 = glam_release!(_unvisited_in_dense_2984, glam_args)
                _unvisited_size_3001 = glam_size(unvisited, 0)
                _frontier_negated_3004 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _frontier_negated_3004, _unvisited_alt_2982, _unvisited_size_3001, G, frontier, level, level_idx, unvisited, ) = kernel_aa7a1ffccc3843b988fa75313e41cda1(_frontier_size_3002, _frontier_stored_3003, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_size_3001, G, frontier, level, level_idx, unvisited, _frontier_negated_3004)
                _frontier_size_3002 = glam_release!(_frontier_size_3002, glam_args)
                _frontier_stored_3003 = glam_release!(_frontier_stored_3003, glam_args)
                _unvisited_stored_3005 = glam_nnz(unvisited, _unvisited_nnz_count_2985, 0)
                _unvisited_est_3006 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_3000 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_use_dense_3000, G, frontier, level, level_idx, unvisited, ) = kernel_bec6f5c2b8b945daa95de808926b4b59(_unvisited_stored_3005, _frontier_negated_3004, _unvisited_size_3001, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, G, frontier, level, level_idx, unvisited, _unvisited_est_3006, _unvisited_use_dense_3000)
                _frontier_negated_3004 = glam_release!(_frontier_negated_3004, glam_args)
                _unvisited_est_3006 = glam_release!(_unvisited_est_3006, glam_args)
                _unvisited_size_3001 = glam_release!(_unvisited_size_3001, glam_args)
                _unvisited_stored_3005 = glam_release!(_unvisited_stored_3005, glam_args)
                if _unvisited_use_dense_3000[]
                    _unvisited_nnz_delta_5737 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __unvisited_nnz_delta_5737_local_5795 = Finch.Scalar{0, Int64}(0)
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2985, ) = kernel_e00918e51fb84f1183366e094d2e3260(unvisited, frontier, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, G, level, level_idx, _unvisited_nnz_count_2985, _unvisited_nnz_delta_5737, __unvisited_nnz_delta_5737_local_5795, finch_size(unvisited, 0))
                    __unvisited_nnz_delta_5737_local_5795 = glam_release!(__unvisited_nnz_delta_5737_local_5795, glam_args)
                    _unvisited_nnz_delta_5737 = glam_release!(_unvisited_nnz_delta_5737, glam_args)
                    _unvisited_use_dense_3000 = glam_release!(_unvisited_use_dense_3000, glam_args)
                    _unvisited_stored_3007 = glam_nnz(unvisited, _unvisited_nnz_count_2985, 0)
                    _unvisited_size_3008 = glam_size(unvisited, 0)
                    _unvisited_use_dense_3000 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_3009 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_to_sparse_3009, _unvisited_use_dense_3000, G, frontier, level, level_idx, unvisited, ) = kernel_38dc7f09eddb4216b7b9e6f837dc120d(_unvisited_stored_3007, _unvisited_size_3008, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_3000, _unvisited_to_sparse_3009)
                    _unvisited_size_3008 = glam_release!(_unvisited_size_3008, glam_args)
                    _unvisited_stored_3007 = glam_release!(_unvisited_stored_3007, glam_args)
                    if _unvisited_to_sparse_3009[]
                        _unvisited_to_sparse_3009 = glam_release!(_unvisited_to_sparse_3009, glam_args)
                        _unvisited_alt_2982 = glam_release!(_unvisited_alt_2982, glam_args)
                        _unvisited_alt_2982 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_use_dense_3000, G, frontier, level, level_idx, unvisited, ) = kernel_6ae953008ed44a278ffd24c12884c533(unvisited, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_use_dense_3000, G, frontier, level, level_idx, _unvisited_alt_2982, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_3009 = glam_release!(_unvisited_to_sparse_3009, glam_args)
                    end
                else
                    _unvisited_alt_2982 = glam_release!(_unvisited_alt_2982, glam_args)
                    _unvisited_alt_2982 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_use_dense_3000, G, frontier, level, level_idx, unvisited, ) = kernel_5ebdd4f5c590474a99b7dfc4e50b3951(unvisited, frontier, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_use_dense_3000, G, level, level_idx, _unvisited_alt_2982, finch_size(unvisited, 0))
                end
            else
                _unvisited_in_dense_2984 = glam_release!(_unvisited_in_dense_2984, glam_args)
                _unvisited_size_3010 = glam_size(unvisited, 0)
                _frontier_negated_3011 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _frontier_negated_3011, _unvisited_alt_2982, _unvisited_size_3010, G, frontier, level, level_idx, unvisited, ) = kernel_aa7a1ffccc3843b988fa75313e41cda1(_frontier_size_3002, _frontier_stored_3003, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_size_3010, G, frontier, level, level_idx, unvisited, _frontier_negated_3011)
                _frontier_size_3002 = glam_release!(_frontier_size_3002, glam_args)
                _frontier_stored_3003 = glam_release!(_frontier_stored_3003, glam_args)
                __unvisited_alt_2982_stored_3012 = glam_dimension_size(_unvisited_alt_2982, 0)
                _unvisited_est_3013 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_3000 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_use_dense_3000, G, frontier, level, level_idx, unvisited, ) = kernel_bec6f5c2b8b945daa95de808926b4b59(__unvisited_alt_2982_stored_3012, _frontier_negated_3011, _unvisited_size_3010, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, G, frontier, level, level_idx, unvisited, _unvisited_est_3013, _unvisited_use_dense_3000)
                __unvisited_alt_2982_stored_3012 = glam_release!(__unvisited_alt_2982_stored_3012, glam_args)
                _frontier_negated_3011 = glam_release!(_frontier_negated_3011, glam_args)
                _unvisited_est_3013 = glam_release!(_unvisited_est_3013, glam_args)
                _unvisited_size_3010 = glam_release!(_unvisited_size_3010, glam_args)
                if _unvisited_use_dense_3000[]
                    _unvisited_nnz_count_2985 = glam_release!(_unvisited_nnz_count_2985, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_unvisited_alt_2982, 0), ))
                    _unvisited_nnz_count_2985 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __unvisited_nnz_count_2985_local_6139 = Finch.Scalar{0, Int64}(0)
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2985, ) = kernel_f530e8a3fa8f4f8d945e5e4c80f4496d(_unvisited_alt_2982, frontier, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, G, level, level_idx, unvisited, _unvisited_nnz_count_2985, __unvisited_nnz_count_2985_local_6139, finch_size(_unvisited_alt_2982, 0))
                    __unvisited_nnz_count_2985_local_6139 = glam_release!(__unvisited_nnz_count_2985_local_6139, glam_args)
                    _unvisited_use_dense_3000 = glam_release!(_unvisited_use_dense_3000, glam_args)
                    _unvisited_stored_3014 = glam_nnz(unvisited, _unvisited_nnz_count_2985, 0)
                    _unvisited_size_3015 = glam_size(unvisited, 0)
                    _unvisited_use_dense_3000 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_3016 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_to_sparse_3016, _unvisited_use_dense_3000, G, frontier, level, level_idx, unvisited, ) = kernel_38dc7f09eddb4216b7b9e6f837dc120d(_unvisited_stored_3014, _unvisited_size_3015, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_3000, _unvisited_to_sparse_3016)
                    _unvisited_size_3015 = glam_release!(_unvisited_size_3015, glam_args)
                    _unvisited_stored_3014 = glam_release!(_unvisited_stored_3014, glam_args)
                    if _unvisited_to_sparse_3016[]
                        _unvisited_to_sparse_3016 = glam_release!(_unvisited_to_sparse_3016, glam_args)
                        _unvisited_alt_2982 = glam_release!(_unvisited_alt_2982, glam_args)
                        _unvisited_alt_2982 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_use_dense_3000, G, frontier, level, level_idx, unvisited, ) = kernel_6ae953008ed44a278ffd24c12884c533(unvisited, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_use_dense_3000, G, frontier, level, level_idx, _unvisited_alt_2982, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_3016 = glam_release!(_unvisited_to_sparse_3016, glam_args)
                    end
                else
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_use_dense_3000, G, frontier, level, level_idx, unvisited, ) = kernel_89a00b231ade45f09eef245b8d88d065(_unvisited_alt_2982, frontier, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_use_dense_3000, G, level, level_idx, unvisited, finch_size(_unvisited_alt_2982, 0))
                end
            end
            _unvisited_in_dense_2984 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, _unvisited_use_dense_3000, G, frontier, level, level_idx, unvisited, ) = kernel_9a6bf1689b8d439192d80151576dcc73(_unvisited_use_dense_3000, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_2984)
            _frontier_stored_2961 = glam_dimension_size(frontier, 0)
            _G_size_2962 = glam_size(G, 0)
            if _unvisited_use_dense_3000[]
                _unvisited_use_dense_3000 = glam_release!(_unvisited_use_dense_3000, glam_args)
                _unvisited_stored_2964 = glam_nnz(unvisited, _unvisited_nnz_count_2985, 0)
                __G_T_2960_size_2965 = glam_size(_G_T_2960, 0)
                _frontier_size_2967 = glam_size(frontier, 0)
                _push_pull_cost_2968 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2969 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2970 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _push_pull_condition_2970, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_cbee1bec72f6416f9bb96a17312e7a9d(_frontier_stored_2961, _G_size_2962, _G_stored_2963, _unvisited_stored_2964, __G_T_2960_size_2965, __G_T_2960_stored_2966, _frontier_size_2967, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _push_pull_cost_2968, _push_pull_cost_2969, _push_pull_condition_2970)
                __G_T_2960_size_2965 = glam_release!(__G_T_2960_size_2965, glam_args)
                _G_size_2962 = glam_release!(_G_size_2962, glam_args)
                _frontier_size_2967 = glam_release!(_frontier_size_2967, glam_args)
                _frontier_stored_2961 = glam_release!(_frontier_stored_2961, glam_args)
                _push_pull_cost_2968 = glam_release!(_push_pull_cost_2968, glam_args)
                _push_pull_cost_2969 = glam_release!(_push_pull_cost_2969, glam_args)
                _unvisited_stored_2964 = glam_release!(_unvisited_stored_2964, glam_args)
                if _push_pull_condition_2970[]
                    _push_pull_condition_2970 = glam_release!(_push_pull_condition_2970, glam_args)
                    ___frontier_2957_alt_3018_size_3063 = glam_size(__frontier_2957_alt_3018, 0)
                    _frontier_stored_3064 = glam_dimension_size(frontier, 0)
                    _G_size_3065 = glam_size(G, 0)
                    _unvisited_stored_3067 = glam_nnz(unvisited, _unvisited_nnz_count_2985, 0)
                    __frontier_2957_est_3068 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2957_use_dense_3062 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3062, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_e30acec165e84b46b6cc27a9db82f11b(_frontier_stored_3064, _G_size_3065, _G_stored_3066, _unvisited_stored_3067, ___frontier_2957_alt_3018_size_3063, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_est_3068, __frontier_2957_use_dense_3062)
                    ___frontier_2957_alt_3018_size_3063 = glam_release!(___frontier_2957_alt_3018_size_3063, glam_args)
                    __frontier_2957_est_3068 = glam_release!(__frontier_2957_est_3068, glam_args)
                    _G_size_3065 = glam_release!(_G_size_3065, glam_args)
                    _frontier_stored_3064 = glam_release!(_frontier_stored_3064, glam_args)
                    _unvisited_stored_3067 = glam_release!(_unvisited_stored_3067, glam_args)
                    if __frontier_2957_use_dense_3062[]
                        ___frontier_2957_alt_3018_nnz_count_3021 = glam_release!(___frontier_2957_alt_3018_nnz_count_3021, glam_args)
                        __frontier_2957_alt_3018 = glam_release!(__frontier_2957_alt_3018, glam_args)
                        __frontier_2957_alt_3018 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2957_alt_3018_nnz_count_3021 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        ____frontier_2957_alt_3018_nnz_count_3021_local_6501 = Finch.Scalar{0, Int64}(0)
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ___frontier_2957_alt_3018_nnz_count_3021, ) = kernel_067e5cf0c67f48bebb2cdfe9ca0a7a5e(frontier, G, unvisited, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, level, level_idx, __frontier_2957_alt_3018, ___frontier_2957_alt_3018_nnz_count_3021, ____frontier_2957_alt_3018_nnz_count_3021_local_6501, finch_size(frontier, 0), finch_size(G, 1))
                        ____frontier_2957_alt_3018_nnz_count_3021_local_6501 = glam_release!(____frontier_2957_alt_3018_nnz_count_3021_local_6501, glam_args)
                        __frontier_2957_use_dense_3062 = glam_release!(__frontier_2957_use_dense_3062, glam_args)
                        ___frontier_2957_alt_3018_stored_3069 = glam_nnz(__frontier_2957_alt_3018, ___frontier_2957_alt_3018_nnz_count_3021, 0)
                        ___frontier_2957_alt_3018_size_3070 = glam_size(__frontier_2957_alt_3018, 0)
                        __frontier_2957_use_dense_3062 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2957_to_sparse_3071 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_to_sparse_3071, __frontier_2957_use_dense_3062, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_8f96b1db72914b95b2c9cc6c06cc1703(___frontier_2957_alt_3018_stored_3069, ___frontier_2957_alt_3018_size_3070, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_use_dense_3062, __frontier_2957_to_sparse_3071)
                        ___frontier_2957_alt_3018_size_3070 = glam_release!(___frontier_2957_alt_3018_size_3070, glam_args)
                        ___frontier_2957_alt_3018_stored_3069 = glam_release!(___frontier_2957_alt_3018_stored_3069, glam_args)
                        if __frontier_2957_to_sparse_3071[]
                            __frontier_2957_to_sparse_3071 = glam_release!(__frontier_2957_to_sparse_3071, glam_args)
                            _frontier_2957 = glam_release!(_frontier_2957, glam_args)
                            _frontier_2957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2957_alt_3018, 0), ))
                            (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3062, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_2c0d4f6720ba4c65901821d86222dc4b(__frontier_2957_alt_3018, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_use_dense_3062, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _frontier_2957, finch_size(__frontier_2957_alt_3018, 0))
                        else
                            __frontier_2957_to_sparse_3071 = glam_release!(__frontier_2957_to_sparse_3071, glam_args)
                        end
                    else
                        _frontier_2957 = glam_release!(_frontier_2957, glam_args)
                        _frontier_2957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3062, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_5db423ff39e94f269afd23bd79d5c8bb(frontier, G, unvisited, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3062, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, level, level_idx, _frontier_2957, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    __frontier_2957_in_dense_3020 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_ac00f5a1c5994d9bb4a745d06a4e0fca(__frontier_2957_use_dense_3062, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_in_dense_3020)
                    __frontier_2957_use_dense_3062 = glam_release!(__frontier_2957_use_dense_3062, glam_args)
                else
                    _push_pull_condition_2970 = glam_release!(_push_pull_condition_2970, glam_args)
                    ___frontier_2957_alt_3018_size_3073 = glam_size(__frontier_2957_alt_3018, 0)
                    __G_T_2960_size_3074 = glam_size(_G_T_2960, 0)
                    _unvisited_stored_3075 = glam_nnz(unvisited, _unvisited_nnz_count_2985, 0)
                    _frontier_stored_3076 = glam_dimension_size(frontier, 0)
                    _frontier_size_3078 = glam_size(frontier, 0)
                    __frontier_2957_est_3079 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2957_use_dense_3072 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3072, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_c0c59c6dc0c447d5ad481c4cd5eafd31(__G_T_2960_size_3074, _unvisited_stored_3075, _frontier_stored_3076, __G_T_2960_stored_3077, _frontier_size_3078, ___frontier_2957_alt_3018_size_3073, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_est_3079, __frontier_2957_use_dense_3072)
                    ___frontier_2957_alt_3018_size_3073 = glam_release!(___frontier_2957_alt_3018_size_3073, glam_args)
                    __G_T_2960_size_3074 = glam_release!(__G_T_2960_size_3074, glam_args)
                    __frontier_2957_est_3079 = glam_release!(__frontier_2957_est_3079, glam_args)
                    _frontier_size_3078 = glam_release!(_frontier_size_3078, glam_args)
                    _frontier_stored_3076 = glam_release!(_frontier_stored_3076, glam_args)
                    _unvisited_stored_3075 = glam_release!(_unvisited_stored_3075, glam_args)
                    if __frontier_2957_use_dense_3072[]
                        ___frontier_2957_alt_3018_nnz_count_3021 = glam_release!(___frontier_2957_alt_3018_nnz_count_3021, glam_args)
                        __frontier_2957_alt_3018 = glam_release!(__frontier_2957_alt_3018, glam_args)
                        __frontier_2957_alt_3018 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2960, 0), ))
                        ___frontier_2957_alt_3018_nnz_count_3021 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_6802 = Finch.ShortCircuitScalar{false, Bool}()
                        ____frontier_2957_alt_3018_nnz_count_3021_local_6862 = Finch.Scalar{0, Int64}(0)
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ___frontier_2957_alt_3018_nnz_count_3021, ) = kernel_7e6cddfeb84e4431893d9a0bcc6609e8(frontier, _G_T_2960, unvisited, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, level, level_idx, __frontier_2957_alt_3018, ___frontier_2957_alt_3018_nnz_count_3021, _short_circuit_6802, ____frontier_2957_alt_3018_nnz_count_3021_local_6862, finch_size(frontier, 0), finch_size(_G_T_2960, 0))
                        ____frontier_2957_alt_3018_nnz_count_3021_local_6862 = glam_release!(____frontier_2957_alt_3018_nnz_count_3021_local_6862, glam_args)
                        __frontier_2957_use_dense_3072 = glam_release!(__frontier_2957_use_dense_3072, glam_args)
                        _short_circuit_6802 = glam_release!(_short_circuit_6802, glam_args)
                        ___frontier_2957_alt_3018_stored_3080 = glam_nnz(__frontier_2957_alt_3018, ___frontier_2957_alt_3018_nnz_count_3021, 0)
                        ___frontier_2957_alt_3018_size_3081 = glam_size(__frontier_2957_alt_3018, 0)
                        __frontier_2957_use_dense_3072 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2957_to_sparse_3082 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_to_sparse_3082, __frontier_2957_use_dense_3072, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_8f96b1db72914b95b2c9cc6c06cc1703(___frontier_2957_alt_3018_stored_3080, ___frontier_2957_alt_3018_size_3081, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_use_dense_3072, __frontier_2957_to_sparse_3082)
                        ___frontier_2957_alt_3018_size_3081 = glam_release!(___frontier_2957_alt_3018_size_3081, glam_args)
                        ___frontier_2957_alt_3018_stored_3080 = glam_release!(___frontier_2957_alt_3018_stored_3080, glam_args)
                        if __frontier_2957_to_sparse_3082[]
                            __frontier_2957_to_sparse_3082 = glam_release!(__frontier_2957_to_sparse_3082, glam_args)
                            _frontier_2957 = glam_release!(_frontier_2957, glam_args)
                            _frontier_2957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2957_alt_3018, 0), ))
                            (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3072, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_2c0d4f6720ba4c65901821d86222dc4b(__frontier_2957_alt_3018, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_use_dense_3072, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _frontier_2957, finch_size(__frontier_2957_alt_3018, 0))
                        else
                            __frontier_2957_to_sparse_3082 = glam_release!(__frontier_2957_to_sparse_3082, glam_args)
                        end
                    else
                        _frontier_2957 = glam_release!(_frontier_2957, glam_args)
                        _frontier_2957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2960, 0), ))
                        _short_circuit_6865 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3072, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_32d80a85bfde4c6b9e174b829e458f4d(frontier, _G_T_2960, unvisited, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3072, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, level, level_idx, _frontier_2957, _short_circuit_6865, finch_size(frontier, 0), finch_size(_G_T_2960, 0))
                        _short_circuit_6865 = glam_release!(_short_circuit_6865, glam_args)
                    end
                    __frontier_2957_in_dense_3020 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_ac00f5a1c5994d9bb4a745d06a4e0fca(__frontier_2957_use_dense_3072, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_in_dense_3020)
                    __frontier_2957_use_dense_3072 = glam_release!(__frontier_2957_use_dense_3072, glam_args)
                end
            else
                _unvisited_use_dense_3000 = glam_release!(_unvisited_use_dense_3000, glam_args)
                _unvisited_stored_2964 = glam_dimension_size(_unvisited_alt_2982, 0)
                __G_T_2960_size_2965 = glam_size(_G_T_2960, 0)
                _frontier_size_2967 = glam_size(frontier, 0)
                _push_pull_cost_2968 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2969 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2970 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _push_pull_condition_2970, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_cbee1bec72f6416f9bb96a17312e7a9d(_frontier_stored_2961, _G_size_2962, _G_stored_2963, _unvisited_stored_2964, __G_T_2960_size_2965, __G_T_2960_stored_2966, _frontier_size_2967, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _push_pull_cost_2968, _push_pull_cost_2969, _push_pull_condition_2970)
                __G_T_2960_size_2965 = glam_release!(__G_T_2960_size_2965, glam_args)
                _G_size_2962 = glam_release!(_G_size_2962, glam_args)
                _frontier_size_2967 = glam_release!(_frontier_size_2967, glam_args)
                _frontier_stored_2961 = glam_release!(_frontier_stored_2961, glam_args)
                _push_pull_cost_2968 = glam_release!(_push_pull_cost_2968, glam_args)
                _push_pull_cost_2969 = glam_release!(_push_pull_cost_2969, glam_args)
                _unvisited_stored_2964 = glam_release!(_unvisited_stored_2964, glam_args)
                if _push_pull_condition_2970[]
                    _push_pull_condition_2970 = glam_release!(_push_pull_condition_2970, glam_args)
                    ___frontier_2957_alt_3018_size_3084 = glam_size(__frontier_2957_alt_3018, 0)
                    _frontier_stored_3085 = glam_dimension_size(frontier, 0)
                    _G_size_3086 = glam_size(G, 0)
                    __unvisited_alt_2982_stored_3088 = glam_dimension_size(_unvisited_alt_2982, 0)
                    __frontier_2957_est_3089 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2957_use_dense_3083 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3083, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_4d6e93555a464b118d09da84c148b362(_frontier_stored_3085, _G_size_3086, _G_stored_3087, __unvisited_alt_2982_stored_3088, ___frontier_2957_alt_3018_size_3084, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_est_3089, __frontier_2957_use_dense_3083)
                    ___frontier_2957_alt_3018_size_3084 = glam_release!(___frontier_2957_alt_3018_size_3084, glam_args)
                    __frontier_2957_est_3089 = glam_release!(__frontier_2957_est_3089, glam_args)
                    __unvisited_alt_2982_stored_3088 = glam_release!(__unvisited_alt_2982_stored_3088, glam_args)
                    _G_size_3086 = glam_release!(_G_size_3086, glam_args)
                    _frontier_stored_3085 = glam_release!(_frontier_stored_3085, glam_args)
                    if __frontier_2957_use_dense_3083[]
                        ___frontier_2957_alt_3018_nnz_count_3021 = glam_release!(___frontier_2957_alt_3018_nnz_count_3021, glam_args)
                        __frontier_2957_alt_3018 = glam_release!(__frontier_2957_alt_3018, glam_args)
                        __frontier_2957_alt_3018 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2957_alt_3018_nnz_count_3021 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        ____frontier_2957_alt_3018_nnz_count_3021_local_7291 = Finch.Scalar{0, Int64}(0)
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ___frontier_2957_alt_3018_nnz_count_3021, ) = kernel_63dacfd2d945475db9217761e921f4fc(frontier, G, _unvisited_alt_2982, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_in_dense_2984, level, level_idx, unvisited, __frontier_2957_alt_3018, ___frontier_2957_alt_3018_nnz_count_3021, ____frontier_2957_alt_3018_nnz_count_3021_local_7291, finch_size(frontier, 0), finch_size(G, 1))
                        ____frontier_2957_alt_3018_nnz_count_3021_local_7291 = glam_release!(____frontier_2957_alt_3018_nnz_count_3021_local_7291, glam_args)
                        __frontier_2957_use_dense_3083 = glam_release!(__frontier_2957_use_dense_3083, glam_args)
                        ___frontier_2957_alt_3018_stored_3090 = glam_nnz(__frontier_2957_alt_3018, ___frontier_2957_alt_3018_nnz_count_3021, 0)
                        ___frontier_2957_alt_3018_size_3091 = glam_size(__frontier_2957_alt_3018, 0)
                        __frontier_2957_use_dense_3083 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2957_to_sparse_3092 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_to_sparse_3092, __frontier_2957_use_dense_3083, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_8f96b1db72914b95b2c9cc6c06cc1703(___frontier_2957_alt_3018_stored_3090, ___frontier_2957_alt_3018_size_3091, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_use_dense_3083, __frontier_2957_to_sparse_3092)
                        ___frontier_2957_alt_3018_size_3091 = glam_release!(___frontier_2957_alt_3018_size_3091, glam_args)
                        ___frontier_2957_alt_3018_stored_3090 = glam_release!(___frontier_2957_alt_3018_stored_3090, glam_args)
                        if __frontier_2957_to_sparse_3092[]
                            __frontier_2957_to_sparse_3092 = glam_release!(__frontier_2957_to_sparse_3092, glam_args)
                            _frontier_2957 = glam_release!(_frontier_2957, glam_args)
                            _frontier_2957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2957_alt_3018, 0), ))
                            (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3083, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_2c0d4f6720ba4c65901821d86222dc4b(__frontier_2957_alt_3018, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_use_dense_3083, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _frontier_2957, finch_size(__frontier_2957_alt_3018, 0))
                        else
                            __frontier_2957_to_sparse_3092 = glam_release!(__frontier_2957_to_sparse_3092, glam_args)
                        end
                    else
                        _frontier_2957 = glam_release!(_frontier_2957, glam_args)
                        _frontier_2957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3083, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_a7d613ee07174cfcbeb1582ece3700c0(frontier, G, _unvisited_alt_2982, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3083, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_alt_2971, _unvisited_in_dense_2984, level, level_idx, unvisited, _frontier_2957, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    __frontier_2957_in_dense_3020 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_ac00f5a1c5994d9bb4a745d06a4e0fca(__frontier_2957_use_dense_3083, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_in_dense_3020)
                    __frontier_2957_use_dense_3083 = glam_release!(__frontier_2957_use_dense_3083, glam_args)
                else
                    _push_pull_condition_2970 = glam_release!(_push_pull_condition_2970, glam_args)
                    ___frontier_2957_alt_3018_size_3094 = glam_size(__frontier_2957_alt_3018, 0)
                    __G_T_2960_size_3095 = glam_size(_G_T_2960, 0)
                    __unvisited_alt_2982_stored_3096 = glam_dimension_size(_unvisited_alt_2982, 0)
                    _frontier_stored_3097 = glam_dimension_size(frontier, 0)
                    _frontier_size_3099 = glam_size(frontier, 0)
                    __frontier_2957_est_3100 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2957_use_dense_3093 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3093, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_d4a7c5a42e9e47f3a662dbce78335707(__G_T_2960_size_3095, __unvisited_alt_2982_stored_3096, _frontier_stored_3097, __G_T_2960_stored_3098, _frontier_size_3099, ___frontier_2957_alt_3018_size_3094, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_est_3100, __frontier_2957_use_dense_3093)
                    ___frontier_2957_alt_3018_size_3094 = glam_release!(___frontier_2957_alt_3018_size_3094, glam_args)
                    __G_T_2960_size_3095 = glam_release!(__G_T_2960_size_3095, glam_args)
                    __frontier_2957_est_3100 = glam_release!(__frontier_2957_est_3100, glam_args)
                    __unvisited_alt_2982_stored_3096 = glam_release!(__unvisited_alt_2982_stored_3096, glam_args)
                    _frontier_size_3099 = glam_release!(_frontier_size_3099, glam_args)
                    _frontier_stored_3097 = glam_release!(_frontier_stored_3097, glam_args)
                    if __frontier_2957_use_dense_3093[]
                        ___frontier_2957_alt_3018_nnz_count_3021 = glam_release!(___frontier_2957_alt_3018_nnz_count_3021, glam_args)
                        __frontier_2957_alt_3018 = glam_release!(__frontier_2957_alt_3018, glam_args)
                        __frontier_2957_alt_3018 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2960, 0), ))
                        ___frontier_2957_alt_3018_nnz_count_3021 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_7592 = Finch.ShortCircuitScalar{false, Bool}()
                        ____frontier_2957_alt_3018_nnz_count_3021_local_7652 = Finch.Scalar{0, Int64}(0)
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ___frontier_2957_alt_3018_nnz_count_3021, ) = kernel_484576538c134756a709401a6ce37347(frontier, _G_T_2960, _unvisited_alt_2982, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_in_dense_2984, G, level, level_idx, unvisited, __frontier_2957_alt_3018, ___frontier_2957_alt_3018_nnz_count_3021, _short_circuit_7592, ____frontier_2957_alt_3018_nnz_count_3021_local_7652, finch_size(frontier, 0), finch_size(_G_T_2960, 0))
                        ____frontier_2957_alt_3018_nnz_count_3021_local_7652 = glam_release!(____frontier_2957_alt_3018_nnz_count_3021_local_7652, glam_args)
                        __frontier_2957_use_dense_3093 = glam_release!(__frontier_2957_use_dense_3093, glam_args)
                        _short_circuit_7592 = glam_release!(_short_circuit_7592, glam_args)
                        ___frontier_2957_alt_3018_stored_3101 = glam_nnz(__frontier_2957_alt_3018, ___frontier_2957_alt_3018_nnz_count_3021, 0)
                        ___frontier_2957_alt_3018_size_3102 = glam_size(__frontier_2957_alt_3018, 0)
                        __frontier_2957_use_dense_3093 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2957_to_sparse_3103 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_to_sparse_3103, __frontier_2957_use_dense_3093, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_8f96b1db72914b95b2c9cc6c06cc1703(___frontier_2957_alt_3018_stored_3101, ___frontier_2957_alt_3018_size_3102, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_use_dense_3093, __frontier_2957_to_sparse_3103)
                        ___frontier_2957_alt_3018_size_3102 = glam_release!(___frontier_2957_alt_3018_size_3102, glam_args)
                        ___frontier_2957_alt_3018_stored_3101 = glam_release!(___frontier_2957_alt_3018_stored_3101, glam_args)
                        if __frontier_2957_to_sparse_3103[]
                            __frontier_2957_to_sparse_3103 = glam_release!(__frontier_2957_to_sparse_3103, glam_args)
                            _frontier_2957 = glam_release!(_frontier_2957, glam_args)
                            _frontier_2957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2957_alt_3018, 0), ))
                            (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3093, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_2c0d4f6720ba4c65901821d86222dc4b(__frontier_2957_alt_3018, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_use_dense_3093, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _frontier_2957, finch_size(__frontier_2957_alt_3018, 0))
                        else
                            __frontier_2957_to_sparse_3103 = glam_release!(__frontier_2957_to_sparse_3103, glam_args)
                        end
                    else
                        _frontier_2957 = glam_release!(_frontier_2957, glam_args)
                        _frontier_2957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2960, 0), ))
                        _short_circuit_7655 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3093, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_223b9cc8d22e4c34bf0f1c309dab15a1(frontier, _G_T_2960, _unvisited_alt_2982, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_use_dense_3093, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_alt_2971, _unvisited_in_dense_2984, G, level, level_idx, unvisited, _frontier_2957, _short_circuit_7655, finch_size(frontier, 0), finch_size(_G_T_2960, 0))
                        _short_circuit_7655 = glam_release!(_short_circuit_7655, glam_args)
                    end
                    __frontier_2957_in_dense_3020 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_ac00f5a1c5994d9bb4a745d06a4e0fca(__frontier_2957_use_dense_3093, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_2957_in_dense_3020)
                    __frontier_2957_use_dense_3093 = glam_release!(__frontier_2957_use_dense_3093, glam_args)
                end
            end
        end
        __frontier_alt_2971_size_2976 = glam_size(_frontier_alt_2971, 0)
        if __frontier_2957_in_dense_3020[]
            __frontier_2957_stored_2977 = glam_nnz(__frontier_2957_alt_3018, ___frontier_2957_alt_3018_nnz_count_3021, 0)
            _frontier_est_2978 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_2975 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _frontier_use_dense_2975, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_419e712f49e64868935442db4475e662(__frontier_2957_stored_2977, __frontier_alt_2971_size_2976, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _frontier_est_2978, _frontier_use_dense_2975)
            __frontier_2957_stored_2977 = glam_release!(__frontier_2957_stored_2977, glam_args)
            __frontier_alt_2971_size_2976 = glam_release!(__frontier_alt_2971_size_2976, glam_args)
            _frontier_est_2978 = glam_release!(_frontier_est_2978, glam_args)
            if _frontier_use_dense_2975[]
                __frontier_alt_2971_nnz_count_2974 = glam_release!(__frontier_alt_2971_nnz_count_2974, glam_args)
                _frontier_alt_2971 = glam_release!(_frontier_alt_2971, glam_args)
                _frontier_alt_2971 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_2957_alt_3018, 0), ))
                __frontier_alt_2971_nnz_count_2974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                ___frontier_alt_2971_nnz_count_2974_local_8069 = Finch.Scalar{0, Int64}(0)
                (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_alt_2971_nnz_count_2974, ) = kernel_df804ba04383485fa0a635f493d30c0f(__frontier_2957_alt_3018, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _frontier_alt_2971, __frontier_alt_2971_nnz_count_2974, ___frontier_alt_2971_nnz_count_2974_local_8069, finch_size(__frontier_2957_alt_3018, 0))
                ___frontier_alt_2971_nnz_count_2974_local_8069 = glam_release!(___frontier_alt_2971_nnz_count_2974_local_8069, glam_args)
                _frontier_use_dense_2975 = glam_release!(_frontier_use_dense_2975, glam_args)
                __frontier_alt_2971_stored_2979 = glam_nnz(_frontier_alt_2971, __frontier_alt_2971_nnz_count_2974, 0)
                __frontier_alt_2971_size_2980 = glam_size(_frontier_alt_2971, 0)
                _frontier_use_dense_2975 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_2981 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _frontier_to_sparse_2981, _frontier_use_dense_2975, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_02d158af535c4bbea5934dec1c4e094c(__frontier_alt_2971_stored_2979, __frontier_alt_2971_size_2980, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _frontier_use_dense_2975, _frontier_to_sparse_2981)
                __frontier_alt_2971_size_2980 = glam_release!(__frontier_alt_2971_size_2980, glam_args)
                __frontier_alt_2971_stored_2979 = glam_release!(__frontier_alt_2971_stored_2979, glam_args)
                if _frontier_to_sparse_2981[]
                    _frontier_to_sparse_2981 = glam_release!(_frontier_to_sparse_2981, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2957_alt_3018, 0), ))
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _frontier_use_dense_2975, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_1622ea9c92f34e8890fc0d9efb6eaeac(__frontier_2957_alt_3018, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _frontier_use_dense_2975, _unvisited_alt_2982, _unvisited_in_dense_2984, G, level, level_idx, unvisited, frontier, finch_size(__frontier_2957_alt_3018, 0))
                else
                    _frontier_to_sparse_2981 = glam_release!(_frontier_to_sparse_2981, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2957_alt_3018, 0), ))
                (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _frontier_use_dense_2975, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_1622ea9c92f34e8890fc0d9efb6eaeac(__frontier_2957_alt_3018, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _frontier_use_dense_2975, _unvisited_alt_2982, _unvisited_in_dense_2984, G, level, level_idx, unvisited, frontier, finch_size(__frontier_2957_alt_3018, 0))
            end
        else
            __frontier_2957_stored_2977 = glam_dimension_size(_frontier_2957, 0)
            _frontier_est_2978 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_2975 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _frontier_use_dense_2975, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_419e712f49e64868935442db4475e662(__frontier_2957_stored_2977, __frontier_alt_2971_size_2976, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _frontier_est_2978, _frontier_use_dense_2975)
            __frontier_2957_stored_2977 = glam_release!(__frontier_2957_stored_2977, glam_args)
            __frontier_alt_2971_size_2976 = glam_release!(__frontier_alt_2971_size_2976, glam_args)
            _frontier_est_2978 = glam_release!(_frontier_est_2978, glam_args)
            if _frontier_use_dense_2975[]
                __frontier_alt_2971_nnz_count_2974 = glam_release!(__frontier_alt_2971_nnz_count_2974, glam_args)
                _frontier_alt_2971 = glam_release!(_frontier_alt_2971, glam_args)
                _frontier_alt_2971 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_2957, 0), ))
                __frontier_alt_2971_nnz_count_2974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                ___frontier_alt_2971_nnz_count_2974_local_8372 = Finch.Scalar{0, Int64}(0)
                (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, __frontier_alt_2971_nnz_count_2974, ) = kernel_5c1cfb5b20d84a76b95b2204ddc9fbbb(_frontier_2957, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _frontier_alt_2971, __frontier_alt_2971_nnz_count_2974, ___frontier_alt_2971_nnz_count_2974_local_8372, finch_size(_frontier_2957, 0))
                ___frontier_alt_2971_nnz_count_2974_local_8372 = glam_release!(___frontier_alt_2971_nnz_count_2974_local_8372, glam_args)
                _frontier_use_dense_2975 = glam_release!(_frontier_use_dense_2975, glam_args)
                __frontier_alt_2971_stored_2979 = glam_nnz(_frontier_alt_2971, __frontier_alt_2971_nnz_count_2974, 0)
                __frontier_alt_2971_size_2980 = glam_size(_frontier_alt_2971, 0)
                _frontier_use_dense_2975 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_2981 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _frontier_to_sparse_2981, _frontier_use_dense_2975, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_02d158af535c4bbea5934dec1c4e094c(__frontier_alt_2971_stored_2979, __frontier_alt_2971_size_2980, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, _frontier_use_dense_2975, _frontier_to_sparse_2981)
                __frontier_alt_2971_size_2980 = glam_release!(__frontier_alt_2971_size_2980, glam_args)
                __frontier_alt_2971_stored_2979 = glam_release!(__frontier_alt_2971_stored_2979, glam_args)
                if _frontier_to_sparse_2981[]
                    _frontier_to_sparse_2981 = glam_release!(_frontier_to_sparse_2981, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_2971, 0), ))
                    (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _frontier_use_dense_2975, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_877628c14a5446128f19783f640f0563(_frontier_alt_2971, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_use_dense_2975, _unvisited_alt_2982, _unvisited_in_dense_2984, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_2971, 0))
                else
                    _frontier_to_sparse_2981 = glam_release!(_frontier_to_sparse_2981, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_2957, 0), ))
                (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _frontier_use_dense_2975, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_335005ba758a411b92e6abc560b93b18(_frontier_2957, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_alt_2971, _frontier_use_dense_2975, _unvisited_alt_2982, _unvisited_in_dense_2984, G, level, level_idx, unvisited, frontier, finch_size(_frontier_2957, 0))
            end
        end
        _frontier_in_dense_2973 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _frontier_in_dense_2973, _frontier_use_dense_2975, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, ) = kernel_287e63828d7d40c3b4acff2e43a6b12c(_frontier_use_dense_2975, level_idx, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, unvisited, _frontier_in_dense_2973)
        if _frontier_use_dense_2975[]
            _frontier_use_dense_2975 = glam_release!(_frontier_use_dense_2975, glam_args)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _nonempty_local_8614 = Finch.Scalar{false, Bool}(false)
            (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _frontier_in_dense_2973, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_2b8b12a8d6344ee9b889892854a5b28c(_frontier_alt_2971, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_in_dense_2973, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, unvisited, nonempty, _nonempty_local_8614, finch_size(_frontier_alt_2971, 0))
            _nonempty_local_8614 = glam_release!(_nonempty_local_8614, glam_args)
        else
            _frontier_use_dense_2975 = glam_release!(_frontier_use_dense_2975, glam_args)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _nonempty_local_8677 = Finch.Scalar{false, Bool}(false)
            (__G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _frontier_in_dense_2973, _unvisited_alt_2982, _unvisited_in_dense_2984, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_da4a65ca5c5a438c8c143772cbba7d75(frontier, __G_T_2960_stored_2966, __G_T_2960_stored_3037, __G_T_2960_stored_3057, __G_T_2960_stored_3077, __G_T_2960_stored_3098, __frontier_2957_alt_3018, __frontier_2957_in_dense_3020, _G_T_2960, _G_stored_2963, _G_stored_3026, _G_stored_3046, _G_stored_3066, _G_stored_3087, _frontier_2957, _frontier_alt_2971, _frontier_in_dense_2973, _unvisited_alt_2982, _unvisited_in_dense_2984, G, level, level_idx, unvisited, nonempty, _nonempty_local_8677, finch_size(frontier, 0))
            _nonempty_local_8677 = glam_release!(_nonempty_local_8677, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_2957_alt_3018_nnz_count_3021 = glam_release!(___frontier_2957_alt_3018_nnz_count_3021, glam_args)
    __G_T_2960_stored_2966 = glam_release!(__G_T_2960_stored_2966, glam_args)
    __G_T_2960_stored_3037 = glam_release!(__G_T_2960_stored_3037, glam_args)
    __G_T_2960_stored_3057 = glam_release!(__G_T_2960_stored_3057, glam_args)
    __G_T_2960_stored_3077 = glam_release!(__G_T_2960_stored_3077, glam_args)
    __G_T_2960_stored_3098 = glam_release!(__G_T_2960_stored_3098, glam_args)
    __frontier_2957_alt_3018 = glam_release!(__frontier_2957_alt_3018, glam_args)
    __frontier_alt_2971_nnz_count_2974 = glam_release!(__frontier_alt_2971_nnz_count_2974, glam_args)
    _G_T_2960 = glam_release!(_G_T_2960, glam_args)
    _G_stored_2963 = glam_release!(_G_stored_2963, glam_args)
    _G_stored_3026 = glam_release!(_G_stored_3026, glam_args)
    _G_stored_3046 = glam_release!(_G_stored_3046, glam_args)
    _G_stored_3066 = glam_release!(_G_stored_3066, glam_args)
    _G_stored_3087 = glam_release!(_G_stored_3087, glam_args)
    _frontier_2957 = glam_release!(_frontier_2957, glam_args)
    _frontier_alt_2971 = glam_release!(_frontier_alt_2971, glam_args)
    _unvisited_alt_2982 = glam_release!(_unvisited_alt_2982, glam_args)
    _unvisited_nnz_count_2985 = glam_release!(_unvisited_nnz_count_2985, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_2973[]
        _frontier_in_dense_2973 = glam_release!(_frontier_in_dense_2973, glam_args)
    else
        _frontier_in_dense_2973 = glam_release!(_frontier_in_dense_2973, glam_args)
    end
    _unvisited_in_alt_3017 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_2957_in_dense_3020, _unvisited_in_alt_3017, level, ) = kernel_b4cad48e822a4f6393b5e67405d1738f(_unvisited_in_dense_2984, __frontier_2957_in_dense_3020, level, _unvisited_in_alt_3017)
    _unvisited_in_dense_2984 = glam_release!(_unvisited_in_dense_2984, glam_args)
    if _unvisited_in_alt_3017[]
        _unvisited_in_alt_3017 = glam_release!(_unvisited_in_alt_3017, glam_args)
    else
        _unvisited_in_alt_3017 = glam_release!(_unvisited_in_alt_3017, glam_args)
    end
    if __frontier_2957_in_dense_3020[]
        __frontier_2957_in_dense_3020 = glam_release!(__frontier_2957_in_dense_3020, glam_args)
    else
        __frontier_2957_in_dense_3020 = glam_release!(__frontier_2957_in_dense_3020, glam_args)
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
