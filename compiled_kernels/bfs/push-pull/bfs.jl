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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#3480 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#3480_local#3619 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, frontier, level, level_idx, nonempty, unvisited, #unvisited_nnz_count#3480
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
    Finch.@finch_kernel function kernel_b96e4dfcb4884d52b13622b6c3343616(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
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
# arguments: ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#3468 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, #G_T#3456, #G_stored#3458, #G_stored#3459, #frontier#3453, #frontier_alt#3466, #frontier_in_dense#3468, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_eb0c2992c2c2461785310fac0262ad19(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v2,v3,v4,v5,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 2
# arguments: ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#3468 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, #G_T#3456, #G_stored#3458, #G_stored#3459, #frontier#3453, #frontier_alt#3466, #frontier_in_dense#3468, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_62d24bdde25b43a18babdce5ee84163d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := true
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 3
# arguments: ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#3468 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #frontier#3453, #frontier_alt#3466, #frontier_in_dense#3468, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ee16682802f5475c9d14edc55e817855(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := false
        return v0,v1,v2,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 4
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #level_idx_local#3822 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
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
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = Finch.Scalar{0, Int64}(0)
        v32 = 1
    Finch.@finch_kernel function kernel_f901a037021d4084936731cff927479f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31 .= 0
        v31[] := v2[]
        for v43 = 1:v32
            v0[v43] |= (v1[v43] * v31[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v1,v26,v27,v28,v29,v0,v2,v30
    end
end)

# block kernel 5
# arguments: #unvisited_stored#3484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3466_size#3483 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#3482 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#3485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#3481 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_use_dense#3481, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_594bd7daebe74546829f9f5f41fc6242(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(min(v0[],max(v1[],1)),v2[])
        v34[] := (v33[] > (0.04 * v2[]))
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v34,v28,v29,v30,v31,v32
    end
end)

# block kernel 6
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_count#3480 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#4058 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#4058_local#4136 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#3480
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Scalar{0, Int64}(0)
        v33 = 1
    Finch.@finch_kernel function kernel_3b4f71695e8b443f96ae84f59fc5ec41(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33)
        v32 .= 0
        for v44 = 1:v33
            v32[] += Finch.and(v0[v44],v1[v44])
        end
        v30[] += -(v32[])
        for v45 = 1:v33
            v0[v45] &= !(v1[v45])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v1,v25,v26,v27,v28,v29,v0,v30
    end
end)

# block kernel 7
# arguments: #unvisited_stored#3486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#3487 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#3481 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#3488 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_to_sparse#3488, #unvisited_use_dense#3481, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v33 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7428b2d80ea644eeaac7422db25aa4fd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33)
        v32[] := (v0[] > (0.04 * v1[]))
        v33 .= false
        v33[] <<Finch.initwrite(false)>>= !(v32[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v33,v32,v27,v28,v29,v30,v31
    end
end)

# block kernel 8
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#3481 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_use_dense#3481, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v31 = 1
    Finch.@finch_kernel function kernel_42c8521da6dc4542a258aac236fa6b59(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v30 .= false
        for v42 = 1:v31
            let v43 = v0[v42]
                if !isequal(v43,false)
                    v30[v42] <<Finch.initwrite(false)>>= v43
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v30,v25,v26,v27,v28,v29,v0
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#3481 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_use_dense#3481, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v31 = 1
    Finch.@finch_kernel function kernel_ebe07a3943f141ccaca030558c6a6442(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v30 .= false
        for v42 = 1:v31
            let v43 = v1[v42]
                let v44 = v0[v42]
                    if !isequal(Finch.and(v44,!(v43)),false)
                        v30[v42] <<Finch.initwrite(false)>>= Finch.and(v44,!(v43))
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v1,v30,v25,v26,v27,v28,v29,v0
    end
end)

# block kernel 10
# arguments: ##unvisited_alt#3477_stored#3490 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3466_size#3483 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#3489 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#3491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#3481 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_use_dense#3481, G, frontier, level, level_idx, unvisited
# reuses kernel_594bd7daebe74546829f9f5f41fc6242

# block kernel 11
# arguments: #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#3480 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#3480_local#4521 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#3480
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Scalar{0, Int64}(0)
        v32 = 1
    Finch.@finch_kernel function kernel_266795e61fa74492bd9e79cb7a0ba25b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v29 .= false
        v31 .= 0
        for v43 = 1:v32
            let v44 = v1[v43]
                let v45 = v0[v43]
                    v29[v43] <<Finch.initwrite(false)>>= Finch.and(v45,!(v44))
                    v31[] += !isequal(Finch.and(v45,!(v44)),false)
                end
            end
        end
        v30 .= 0
        v30[] := v31[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v1,v0,v25,v26,v27,v28,v29,v30
    end
end)

# block kernel 12
# arguments: #unvisited_stored#3492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#3493 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#3481 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#3494 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_to_sparse#3494, #unvisited_use_dense#3481, G, frontier, level, level_idx, unvisited
# reuses kernel_7428b2d80ea644eeaac7422db25aa4fd

# block kernel 13
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#3481 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_use_dense#3481, G, frontier, level, level_idx, unvisited
# reuses kernel_42c8521da6dc4542a258aac236fa6b59

# block kernel 14
# arguments: #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#3481 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_use_dense#3481, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = 1
    Finch.@finch_kernel function kernel_ce07376d2d80460c992e8761f0b6b802(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        for v42 = 1:v31
            v0[v42] &= !(v1[v42])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v1,v0,v25,v26,v27,v28,v29,v30
    end
end)

# block kernel 15
# arguments: #unvisited_use_dense#3481 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, #unvisited_use_dense#3481, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_072a8fbdb942416f9eb4737f40d6f38c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v31 .= false
        v31[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v31,v0,v26,v27,v28,v29,v30
    end
end)

# block kernel 16
# arguments: #frontier_stored#3457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#3460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#3463 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#3464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#3465 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #push_pull_condition#3465, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_359c60c08c2f46f9bd94c16763647907(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v33[] := (max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1))
        v34[] := (max(min(v4[],v3[]),1) * max(min(v0[],v5[]),1))
        v35[] := (v33[] <= v34[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v2,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v35,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 17
# arguments: ##frontier_alt#3466_stored#3519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#3522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#3453_alt#3513_size#3518 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_est#3523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_use_dense#3517 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3517, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0a0bea5719e7466a896409d46d5130f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v35[] := (v34[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v35,v16,v17,v18,v1,v2,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 18
# arguments: #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#3453_alt#3513_nnz_count#3516 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#3453_alt#3513_nnz_count#3516_local#4995 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited, ###frontier#3453_alt#3513_nnz_count#3516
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Scalar{0, Int64}(0)
        v33 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_cb08af25b0b5420c8fc3818276177fb4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v35)
        v30 .= false
        for v44 = 1:v33
            let v45 = v0[v44]
                if !isequal(v45,false)
                    for v46 = 1:v35
                        v30[v46] |= Finch.and(Finch.and(v45,v1[v46,v44]),v2[v46])
                    end
                end
            end
        end
        v32 .= 0
        for v47 = 1:v35
            v32[] += !isequal(v30[v47],false)
        end
        v31 .= 0
        v31[] := v32[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v30,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v0,v25,v26,v1,v27,v28,v29,v2,v31
    end
end)

# block kernel 19
# arguments: ###frontier#3453_alt#3513_stored#3524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#3453_alt#3513_size#3525 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_use_dense#3517 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#3453_to_sparse#3526 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_to_sparse#3526, ##frontier#3453_use_dense#3517, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v34 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7ff391cdc5734da68c5e39a4bbebea31(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := (v0[] > (0.04 * v1[]))
        v34 .= false
        v34[] <<Finch.initwrite(false)>>= !(v33[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v34,v33,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 20
# arguments: ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_use_dense#3517 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3517, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v32 = 1
    Finch.@finch_kernel function kernel_c35651e97f3548099fa31b8accc8cc0d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31 .= false
        for v43 = 1:v32
            let v44 = v0[v43]
                if !isequal(v44,false)
                    v31[v43] <<Finch.initwrite(false)>>= v44
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v31,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

# block kernel 21
# arguments: #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_use_dense#3517 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3517, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v32 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_ae1431e0038241e49fc60fa2a1b73c74(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v34)
        v31 .= false
        for v43 = 1:v32
            let v44 = v0[v43]
                if !isequal(v44,false)
                    for v45 = 1:v34
                        let v46 = v2[v45]
                            let v47 = v1[v45,v43]
                                if !isequal(Finch.and(Finch.and(v44,v47),v46),false)
                                    v31[v45] |= Finch.and(Finch.and(v44,v47),v46)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v31,v0,v26,v27,v1,v28,v29,v30,v2
    end
end)

# block kernel 22
# arguments: ##frontier#3453_use_dense#3517 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9399c4fd5e6841fdbcae3b6dfaef95b1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v32 .= false
        v32[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v32,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31
    end
end)

# block kernel 23
# arguments: ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#3530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3466_size#3531 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#3453_alt#3513_size#3528 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_est#3533 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_use_dense#3527 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3527, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2297f9d8a9d1440da98f39336fe7b67f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v35[] := (v34[] > (0.04 * v4[]))
        return v5,v6,v0,v3,v7,v8,v9,v10,v11,v12,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 24
# arguments: #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#3453_alt#3513_nnz_count#3516 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#5392 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool), ####frontier#3453_alt#3513_nnz_count#3516_local#5472 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited, ###frontier#3453_alt#3513_nnz_count#3516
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
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.ShortCircuitScalar{false, Bool}()
        v33 = Finch.Scalar{0, Int64}(0)
        v34 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_650e6c4ba2e149ac93504e0203252ea2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v30 .= false
        v33 .= 0
        for v45 = 1:v35
            let v46 = v2[v45]
                if !isequal(v46,false)
                    v32 .= false
                    for v47 = 1:v34
                        v32[] |= Finch.and(Finch.and(v0[v47],v1[v47,v45]),v46)
                    end
                    v30[v45] |= v32[]
                    v33[] += !isequal(v32[],false)
                end
            end
        end
        v31 .= 0
        v31[] := v33[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v30,v1,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v24,v25,v26,v27,v28,v29,v2,v31
    end
end)

# block kernel 25
# arguments: ###frontier#3453_alt#3513_stored#3534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#3453_alt#3513_size#3535 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_use_dense#3527 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#3453_to_sparse#3536 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_to_sparse#3536, ##frontier#3453_use_dense#3527, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_7ff391cdc5734da68c5e39a4bbebea31

# block kernel 26
# arguments: ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_use_dense#3527 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3527, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_c35651e97f3548099fa31b8accc8cc0d

# block kernel 27
# arguments: #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_use_dense#3527 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#5475 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3527, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v32 = Finch.ShortCircuitScalar{false, Bool}()
        v33 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_5a73ca1529664aa7aa92ecf4e600674d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v31 .= false
        for v44 = 1:v34
            let v45 = v2[v44]
                if !isequal(v45,false)
                    v32 .= false
                    for v46 = 1:v33
                        v32[] |= Finch.and(Finch.and(v0[v46],v1[v46,v44]),v45)
                    end
                    if !isequal(v32[],false)
                        v31[v44] |= v32[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v31,v0,v25,v26,v27,v28,v29,v30,v2
    end
end)

# block kernel 28
# arguments: ##frontier#3453_use_dense#3527 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_9399c4fd5e6841fdbcae3b6dfaef95b1

# block kernel 29
# arguments: #frontier_stored#3457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#3460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#3463 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#3464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#3465 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #push_pull_condition#3465, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_359c60c08c2f46f9bd94c16763647907

# block kernel 30
# arguments: ##frontier_alt#3466_stored#3539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#3477_stored#3542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#3453_alt#3513_size#3538 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_est#3543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_use_dense#3537 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3537, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_095fa3831caa493b86184299d901fdb0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v35[] := (v34[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v35,v16,v17,v18,v19,v20,v1,v2,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 31
# arguments: #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#3453_alt#3513_nnz_count#3516 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#3453_alt#3513_nnz_count#3516_local#6033 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited, ###frontier#3453_alt#3513_nnz_count#3516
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Scalar{0, Int64}(0)
        v33 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_a038a5a4f2354153aa4b30fd3cbb483c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v35)
        v30 .= false
        for v44 = 1:v33
            let v45 = v0[v44]
                if !isequal(v45,false)
                    for v46 = 1:v35
                        v30[v46] |= Finch.and(Finch.and(v45,v1[v46,v44]),v2[Finch.follow(v46)])
                    end
                end
            end
        end
        v32 .= 0
        for v47 = 1:v35
            v32[] += !isequal(v30[v47],false)
        end
        v31 .= 0
        v31[] := v32[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v30,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v0,v2,v25,v1,v26,v27,v28,v29,v31
    end
end)

# block kernel 32
# arguments: ###frontier#3453_alt#3513_stored#3544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#3453_alt#3513_size#3545 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_use_dense#3537 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#3453_to_sparse#3546 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_to_sparse#3546, ##frontier#3453_use_dense#3537, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_7ff391cdc5734da68c5e39a4bbebea31

# block kernel 33
# arguments: ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_use_dense#3537 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3537, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_c35651e97f3548099fa31b8accc8cc0d

# block kernel 34
# arguments: #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_use_dense#3537 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3537, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v32 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_efcf0d32816e4dc3983c9b9133da38df(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v34)
        v31 .= false
        for v43 = 1:v32
            let v44 = v0[v43]
                if !isequal(v44,false)
                    for v45 = 1:v34
                        let v46 = v2[Finch.follow(v45)]
                            let v47 = v1[v45,v43]
                                if !isequal(Finch.and(Finch.and(v44,v47),v46),false)
                                    v31[v45] |= Finch.and(Finch.and(v44,v47),v46)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v31,v0,v2,v26,v1,v27,v28,v29,v30
    end
end)

# block kernel 35
# arguments: ##frontier#3453_use_dense#3537 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_9399c4fd5e6841fdbcae3b6dfaef95b1

# block kernel 36
# arguments: ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#3477_stored#3550 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3466_size#3551 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#3453_alt#3513_size#3548 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_est#3553 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_use_dense#3547 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3547, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0d7a2b14c75046e183f85f0a6faef8de(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v35[] := (v34[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v0,v3,v9,v10,v11,v12,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 37
# arguments: #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#3453_alt#3513_nnz_count#3516 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#6430 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool), ####frontier#3453_alt#3513_nnz_count#3516_local#6510 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited, ###frontier#3453_alt#3513_nnz_count#3516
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
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.ShortCircuitScalar{false, Bool}()
        v33 = Finch.Scalar{0, Int64}(0)
        v34 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_141c480585f847848e0a5607c0a69418(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v30 .= false
        v33 .= 0
        for v45 = 1:v35
            let v46 = v2[v45]
                if !isequal(v46,false)
                    v32 .= false
                    for v47 = 1:v34
                        v32[] |= Finch.and(Finch.and(v0[v47],v1[v47,v45]),v46)
                    end
                    v30[v45] |= v32[]
                    v33[] += !isequal(v32[],false)
                end
            end
        end
        v31 .= 0
        v31[] := v33[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v30,v1,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v2,v24,v25,v26,v27,v28,v29,v31
    end
end)

# block kernel 38
# arguments: ###frontier#3453_alt#3513_stored#3554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#3453_alt#3513_size#3555 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_use_dense#3547 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#3453_to_sparse#3556 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_to_sparse#3556, ##frontier#3453_use_dense#3547, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_7ff391cdc5734da68c5e39a4bbebea31

# block kernel 39
# arguments: ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_use_dense#3547 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3547, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_c35651e97f3548099fa31b8accc8cc0d

# block kernel 40
# arguments: #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_use_dense#3547 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#6513 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3547, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v32 = Finch.ShortCircuitScalar{false, Bool}()
        v33 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_b38fa61b6373487a906dd14c9464e65f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v31 .= false
        for v44 = 1:v34
            let v45 = v2[v44]
                if !isequal(v45,false)
                    v32 .= false
                    for v46 = 1:v33
                        v32[] |= Finch.and(Finch.and(v0[v46],v1[v46,v44]),v45)
                    end
                    if !isequal(v32[],false)
                        v31[v44] |= v32[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v31,v0,v2,v25,v26,v27,v28,v29,v30
    end
end)

# block kernel 41
# arguments: ##frontier#3453_use_dense#3547 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_9399c4fd5e6841fdbcae3b6dfaef95b1

# block kernel 42
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #level_idx_local#3899 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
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
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = Finch.Scalar{0, Int64}(0)
        v32 = 1
    Finch.@finch_kernel function kernel_05bebd5ad92c4e7aa0e3f428a97bfe93(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31 .= 0
        v31[] := v2[]
        for v43 = 1:v32
            v0[v43] |= (v1[v43] * v31[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v1,v0,v2,v30
    end
end)

# block kernel 43
# arguments: #frontier_size#3497 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#3498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_size#3496 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_negated#3499 :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #frontier_negated#3499, #unvisited_alt#3477, #unvisited_size#3496, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v27 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
    Finch.@finch_kernel function kernel_8d1adb1093634edf8ce315ea3e8a1a82(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33)
        v33[] := (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v33,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 44
# arguments: #unvisited_stored#3500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_negated#3499 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#3496 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#3501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#3495 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_use_dense#3495, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d5298828b95940d59b35b051fcab1be5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(min(v0[],max(v1[],1)),v2[])
        v34[] := (v33[] > (0.04 * v2[]))
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v34,v28,v29,v30,v31,v32
    end
end)

# block kernel 45
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_count#3480 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#7062 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#7062_local#7140 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#3480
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Scalar{0, Int64}(0)
        v33 = 1
    Finch.@finch_kernel function kernel_8d48394a731344ffa42bd34a85800cdc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33)
        v32 .= 0
        for v44 = 1:v33
            v32[] += Finch.and(v0[v44],v1[v44])
        end
        v30[] += -(v32[])
        for v45 = 1:v33
            v0[v45] &= !(v1[v45])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v1,v28,v29,v0,v30
    end
end)

# block kernel 46
# arguments: #unvisited_stored#3502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#3503 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#3495 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#3504 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_to_sparse#3504, #unvisited_use_dense#3495, G, frontier, level, level_idx, unvisited
# reuses kernel_7428b2d80ea644eeaac7422db25aa4fd

# block kernel 47
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#3495 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_use_dense#3495, G, frontier, level, level_idx, unvisited
# reuses kernel_42c8521da6dc4542a258aac236fa6b59

# block kernel 48
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#3495 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_use_dense#3495, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v31 = 1
    Finch.@finch_kernel function kernel_192dd85fa4d44d72b47086e315b68941(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v30 .= false
        for v42 = 1:v31
            let v43 = v1[v42]
                let v44 = v0[v42]
                    if !isequal(Finch.and(v44,!(v43)),false)
                        v30[v42] <<Finch.initwrite(false)>>= Finch.and(v44,!(v43))
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v30,v26,v27,v1,v28,v29,v0
    end
end)

# block kernel 49
# arguments: #frontier_size#3497 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#3498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_size#3505 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_negated#3506 :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #frontier_negated#3506, #unvisited_alt#3477, #unvisited_size#3505, G, frontier, level, level_idx, unvisited
# reuses kernel_8d1adb1093634edf8ce315ea3e8a1a82

# block kernel 50
# arguments: ##unvisited_alt#3477_stored#3507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_negated#3506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#3505 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#3508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#3495 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_use_dense#3495, G, frontier, level, level_idx, unvisited
# reuses kernel_d5298828b95940d59b35b051fcab1be5

# block kernel 51
# arguments: #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#3480 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#3480_local#7604 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#3480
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Scalar{0, Int64}(0)
        v32 = 1
    Finch.@finch_kernel function kernel_9ffaec77832c4af39e5680f43db945ee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v29 .= false
        v31 .= 0
        for v43 = 1:v32
            let v44 = v1[v43]
                let v45 = v0[v43]
                    v29[v43] <<Finch.initwrite(false)>>= Finch.and(v45,!(v44))
                    v31[] += !isequal(Finch.and(v45,!(v44)),false)
                end
            end
        end
        v30 .= 0
        v30[] := v31[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v0,v26,v1,v27,v28,v29,v30
    end
end)

# block kernel 52
# arguments: #unvisited_stored#3509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#3510 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#3495 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#3511 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_to_sparse#3511, #unvisited_use_dense#3495, G, frontier, level, level_idx, unvisited
# reuses kernel_7428b2d80ea644eeaac7422db25aa4fd

# block kernel 53
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#3495 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_use_dense#3495, G, frontier, level, level_idx, unvisited
# reuses kernel_42c8521da6dc4542a258aac236fa6b59

# block kernel 54
# arguments: #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#3495 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_use_dense#3495, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = 1
    Finch.@finch_kernel function kernel_b268cf7e2b3f43a68d12ee7de319eabb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        for v42 = 1:v31
            v0[v42] &= !(v1[v42])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v0,v26,v27,v1,v28,v29,v30
    end
end)

# block kernel 55
# arguments: #unvisited_use_dense#3495 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, #unvisited_use_dense#3495, G, frontier, level, level_idx, unvisited
# reuses kernel_072a8fbdb942416f9eb4737f40d6f38c

# block kernel 56
# arguments: #frontier_stored#3457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#3460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#3463 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#3464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#3465 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #push_pull_condition#3465, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_359c60c08c2f46f9bd94c16763647907

# block kernel 57
# arguments: #frontier_stored#3559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#3562 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#3453_alt#3513_size#3558 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_est#3563 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_use_dense#3557 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3557, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a5357f96aa7040ec8834e242ada51b3c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v35[] := (v34[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v35,v16,v17,v18,v19,v20,v21,v22,v1,v2,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 58
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#3453_alt#3513_nnz_count#3516 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#3453_alt#3513_nnz_count#3516_local#8078 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited, ###frontier#3453_alt#3513_nnz_count#3516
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Scalar{0, Int64}(0)
        v33 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_6f28bb4d98034ba49b417efd70aa6017(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v35)
        v30 .= false
        for v44 = 1:v33
            let v45 = v0[v44]
                if !isequal(v45,false)
                    for v46 = 1:v35
                        v30[v46] |= Finch.and(Finch.and(v45,v1[v46,v44]),v2[v46])
                    end
                end
            end
        end
        v32 .= 0
        for v47 = 1:v35
            v32[] += !isequal(v30[v47],false)
        end
        v31 .= 0
        v31[] := v32[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v30,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v1,v0,v28,v29,v2,v31
    end
end)

# block kernel 59
# arguments: ###frontier#3453_alt#3513_stored#3564 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#3453_alt#3513_size#3565 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_use_dense#3557 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#3453_to_sparse#3566 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_to_sparse#3566, ##frontier#3453_use_dense#3557, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_7ff391cdc5734da68c5e39a4bbebea31

# block kernel 60
# arguments: ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_use_dense#3557 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3557, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_c35651e97f3548099fa31b8accc8cc0d

# block kernel 61
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_use_dense#3557 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3557, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v32 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_4d7112552515423c94b3bc65e8c1c754(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v34)
        v31 .= false
        for v43 = 1:v32
            let v44 = v0[v43]
                if !isequal(v44,false)
                    for v45 = 1:v34
                        let v46 = v2[v45]
                            let v47 = v1[v45,v43]
                                if !isequal(Finch.and(Finch.and(v44,v47),v46),false)
                                    v31[v45] |= Finch.and(Finch.and(v44,v47),v46)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v31,v26,v27,v28,v1,v0,v29,v30,v2
    end
end)

# block kernel 62
# arguments: ##frontier#3453_use_dense#3557 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_9399c4fd5e6841fdbcae3b6dfaef95b1

# block kernel 63
# arguments: ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#3570 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#3571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#3453_alt#3513_size#3568 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_est#3573 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_use_dense#3567 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3567, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_26ce315546334054997454f46d626978(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v35[] := (v34[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v0,v3,v11,v12,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 64
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#3453_alt#3513_nnz_count#3516 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#8475 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool), ####frontier#3453_alt#3513_nnz_count#3516_local#8555 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited, ###frontier#3453_alt#3513_nnz_count#3516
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
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.ShortCircuitScalar{false, Bool}()
        v33 = Finch.Scalar{0, Int64}(0)
        v34 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_66801fc5767d49fc9e756833bf7fe881(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v30 .= false
        v33 .= 0
        for v45 = 1:v35
            let v46 = v2[v45]
                if !isequal(v46,false)
                    v32 .= false
                    for v47 = 1:v34
                        v32[] |= Finch.and(Finch.and(v0[Finch.follow(v47)],v1[v47,v45]),v46)
                    end
                    v30[v45] |= v32[]
                    v33[] += !isequal(v32[],false)
                end
            end
        end
        v31 .= 0
        v31[] := v33[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v30,v1,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v0,v28,v29,v2,v31
    end
end)

# block kernel 65
# arguments: ###frontier#3453_alt#3513_stored#3574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#3453_alt#3513_size#3575 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_use_dense#3567 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#3453_to_sparse#3576 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_to_sparse#3576, ##frontier#3453_use_dense#3567, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_7ff391cdc5734da68c5e39a4bbebea31

# block kernel 66
# arguments: ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_use_dense#3567 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3567, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_c35651e97f3548099fa31b8accc8cc0d

# block kernel 67
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_use_dense#3567 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#8558 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3567, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v32 = Finch.ShortCircuitScalar{false, Bool}()
        v33 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_ee62f0375a21429c9bc70c0cc0806b12(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v31 .= false
        for v44 = 1:v34
            let v45 = v2[v44]
                if !isequal(v45,false)
                    v32 .= false
                    for v46 = 1:v33
                        v32[] |= Finch.and(Finch.and(v0[Finch.follow(v46)],v1[v46,v44]),v45)
                    end
                    if !isequal(v32[],false)
                        v31[v44] |= v32[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v31,v25,v26,v27,v28,v0,v29,v30,v2
    end
end)

# block kernel 68
# arguments: ##frontier#3453_use_dense#3567 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_9399c4fd5e6841fdbcae3b6dfaef95b1

# block kernel 69
# arguments: #frontier_stored#3457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#3460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#3463 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#3464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#3465 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #push_pull_condition#3465, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_359c60c08c2f46f9bd94c16763647907

# block kernel 70
# arguments: #frontier_stored#3579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#3477_stored#3582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#3453_alt#3513_size#3578 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_est#3583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_use_dense#3577 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3577, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_433dbd005a1848859fe6a3091422c5bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v35[] := (v34[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v35,v16,v17,v18,v19,v20,v21,v22,v23,v24,v1,v2,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 71
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#3453_alt#3513_nnz_count#3516 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#3453_alt#3513_nnz_count#3516_local#9116 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited, ###frontier#3453_alt#3513_nnz_count#3516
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Scalar{0, Int64}(0)
        v33 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_787d4514518242a9a9044e9263158693(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v35)
        v30 .= false
        for v44 = 1:v33
            let v45 = v0[v44]
                if !isequal(v45,false)
                    for v46 = 1:v35
                        v30[v46] |= Finch.and(Finch.and(v45,v1[v46,v44]),v2[Finch.follow(v46)])
                    end
                end
            end
        end
        v32 .= 0
        for v47 = 1:v35
            v32[] += !isequal(v30[v47],false)
        end
        v31 .= 0
        v31[] := v32[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v30,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v2,v26,v1,v0,v27,v28,v29,v31
    end
end)

# block kernel 72
# arguments: ###frontier#3453_alt#3513_stored#3584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#3453_alt#3513_size#3585 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_use_dense#3577 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#3453_to_sparse#3586 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_to_sparse#3586, ##frontier#3453_use_dense#3577, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_7ff391cdc5734da68c5e39a4bbebea31

# block kernel 73
# arguments: ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_use_dense#3577 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3577, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_c35651e97f3548099fa31b8accc8cc0d

# block kernel 74
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_use_dense#3577 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3577, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v32 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_9e27090cb472420f98c67b4397246022(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v34)
        v31 .= false
        for v43 = 1:v32
            let v44 = v0[v43]
                if !isequal(v44,false)
                    for v45 = 1:v34
                        let v46 = v2[Finch.follow(v45)]
                            let v47 = v1[v45,v43]
                                if !isequal(Finch.and(Finch.and(v44,v47),v46),false)
                                    v31[v45] |= Finch.and(Finch.and(v44,v47),v46)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v31,v26,v2,v27,v1,v0,v28,v29,v30
    end
end)

# block kernel 75
# arguments: ##frontier#3453_use_dense#3577 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_9399c4fd5e6841fdbcae3b6dfaef95b1

# block kernel 76
# arguments: ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#3477_stored#3590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#3591 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#3453_alt#3513_size#3588 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_est#3593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_use_dense#3587 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3587, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e6b602c630394dc3b28ada087e8b23a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v35[] := (v34[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v11,v12,v0,v3,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 77
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#3453_alt#3513_nnz_count#3516 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#9513 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool), ####frontier#3453_alt#3513_nnz_count#3516_local#9593 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited, ###frontier#3453_alt#3513_nnz_count#3516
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
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.ShortCircuitScalar{false, Bool}()
        v33 = Finch.Scalar{0, Int64}(0)
        v34 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_d6cfcfaf4bd5490f96ef0d6fdb56a951(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v30 .= false
        v33 .= 0
        for v45 = 1:v35
            let v46 = v2[v45]
                if !isequal(v46,false)
                    v32 .= false
                    for v47 = 1:v34
                        v32[] |= Finch.and(Finch.and(v0[Finch.follow(v47)],v1[v47,v45]),v46)
                    end
                    v30[v45] |= v32[]
                    v33[] += !isequal(v32[],false)
                end
            end
        end
        v31 .= 0
        v31[] := v33[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v30,v1,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v2,v25,v26,v0,v27,v28,v29,v31
    end
end)

# block kernel 78
# arguments: ###frontier#3453_alt#3513_stored#3594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#3453_alt#3513_size#3595 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_use_dense#3587 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#3453_to_sparse#3596 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_to_sparse#3596, ##frontier#3453_use_dense#3587, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_7ff391cdc5734da68c5e39a4bbebea31

# block kernel 79
# arguments: ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_use_dense#3587 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3587, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_c35651e97f3548099fa31b8accc8cc0d

# block kernel 80
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_use_dense#3587 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#9596 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_use_dense#3587, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v32 = Finch.ShortCircuitScalar{false, Bool}()
        v33 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_a02fd42bc36742ac85c0e64260ba82fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v31 .= false
        for v44 = 1:v34
            let v45 = v2[v44]
                if !isequal(v45,false)
                    v32 .= false
                    for v46 = 1:v33
                        v32[] |= Finch.and(Finch.and(v0[Finch.follow(v46)],v1[v46,v44]),v45)
                    end
                    if !isequal(v32[],false)
                        v31[v44] |= v32[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v31,v25,v2,v26,v27,v0,v28,v29,v30
    end
end)

# block kernel 81
# arguments: ##frontier#3453_use_dense#3587 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_9399c4fd5e6841fdbcae3b6dfaef95b1

# block kernel 82
# arguments: ##frontier#3453_stored#3472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3466_size#3471 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#3473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#3470 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #frontier_use_dense#3470, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_eec7c3cd3707451e97e912c4d05f621b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(max(v0[],1),v1[])
        v35[] := (v34[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v35,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 83
# arguments: ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#3466_nnz_count#3469 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#3466_nnz_count#3469_local#10150 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited, ##frontier_alt#3466_nnz_count#3469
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Scalar{0, Int64}(0)
        v34 = 1
    Finch.@finch_kernel function kernel_f2e235df910e4228bc944256b4c39154(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v31 .= false
        v33 .= 0
        for v45 = 1:v34
            let v46 = v0[v45]
                v31[v45] <<Finch.initwrite(false)>>= v46
                v33[] += !isequal(v46,false)
            end
        end
        v32 .= 0
        v32[] := v33[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v31,v24,v25,v26,v27,v28,v29,v30,v32
    end
end)

# block kernel 84
# arguments: ##frontier_alt#3466_stored#3474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3466_size#3475 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#3470 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#3476 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #frontier_to_sparse#3476, #frontier_use_dense#3470, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v35 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e039243df0514088979f179e2874feb2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := (v0[] > (0.04 * v1[]))
        v35 .= false
        v35[] <<Finch.initwrite(false)>>= !(v34[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v35,v34,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 85
# arguments: ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#3470 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #frontier_use_dense#3470, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v32 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v33 = 1
    Finch.@finch_kernel function kernel_1734fa81c39849e6bfc7487f581bb526(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33)
        v32 .= false
        for v44 = 1:v33
            let v45 = v0[v44]
                if !isequal(v45,false)
                    v32[v44] <<Finch.initwrite(false)>>= v45
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v32,v29,v30,v31
    end
end)

# block kernel 86
# arguments: ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#3470 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #frontier_use_dense#3470, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_1734fa81c39849e6bfc7487f581bb526

# block kernel 87
# arguments: ##frontier#3453_stored#3472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3466_size#3471 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#3473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#3470 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #frontier_use_dense#3470, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_eec7c3cd3707451e97e912c4d05f621b

# block kernel 88
# arguments: #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#3466_nnz_count#3469 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#3466_nnz_count#3469_local#10553 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited, ##frontier_alt#3466_nnz_count#3469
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Scalar{0, Int64}(0)
        v34 = 1
    Finch.@finch_kernel function kernel_090e5a13125844ff8964a34f42cf48a7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v31 .= false
        v33 .= 0
        for v45 = 1:v34
            let v46 = v0[v45]
                v31[v45] <<Finch.initwrite(false)>>= v46
                v33[] += !isequal(v46,false)
            end
        end
        v32 .= 0
        v32[] := v33[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v31,v24,v25,v26,v27,v28,v29,v30,v32
    end
end)

# block kernel 89
# arguments: ##frontier_alt#3466_stored#3474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3466_size#3475 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#3470 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#3476 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #frontier_to_sparse#3476, #frontier_use_dense#3470, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
# reuses kernel_e039243df0514088979f179e2874feb2

# block kernel 90
# arguments: #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#3470 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #frontier_use_dense#3470, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v32 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v33 = 1
    Finch.@finch_kernel function kernel_29c692a7e658465c878fcc3f031162c1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33)
        v32 .= false
        for v44 = 1:v33
            let v45 = v0[v44]
                if !isequal(v45,false)
                    v32[v44] <<Finch.initwrite(false)>>= v45
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v0,v25,v26,v27,v28,v32,v29,v30,v31
    end
end)

# block kernel 91
# arguments: #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#3470 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #frontier_use_dense#3470, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v32 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v33 = 1
    Finch.@finch_kernel function kernel_9d6206a31d254c9dae2dd8e78c2cd5a5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33)
        v32 .= false
        for v44 = 1:v33
            let v45 = v0[v44]
                if !isequal(v45,false)
                    v32[v44] <<Finch.initwrite(false)>>= v45
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v24,v25,v26,v27,v28,v32,v29,v30,v31
    end
end)

# block kernel 92
# arguments: #frontier_use_dense#3470 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#3468 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #frontier_in_dense#3468, #frontier_use_dense#3470, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, unvisited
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e2f5d94f04d0464799c7dcaa88cac94f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33)
        v33 .= false
        v33[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v33,v0,v27,v28,v29,v30,v31,v1,v32
    end
end)

# block kernel 93
# arguments: #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#3468 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#10875 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #frontier_in_dense#3468, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, nonempty, unvisited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v34 = Finch.Scalar{false, Bool}(false)
        v35 = 1
    Finch.@finch_kernel function kernel_b20d5b011d754652accc17e5614b979f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34 .= false
        for v46 = 1:v35
            v34[] |= v0[v46]
        end
        v33 .= false
        v33[] := v34[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v0,v25,v26,v27,v28,v29,v30,v31,v33,v32
    end
end)

# block kernel 94
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#3456_stored#3461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#3456_stored#3592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#3453_alt#3513 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#3456 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#3458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#3453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3466 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#3468 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#3477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#10958 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#3456_stored#3461, ##G_T#3456_stored#3462, ##G_T#3456_stored#3529, ##G_T#3456_stored#3532, ##G_T#3456_stored#3549, ##G_T#3456_stored#3552, ##G_T#3456_stored#3569, ##G_T#3456_stored#3572, ##G_T#3456_stored#3589, ##G_T#3456_stored#3592, ##frontier#3453_alt#3513, ##frontier#3453_in_dense#3515, #G_T#3456, #G_stored#3458, #G_stored#3459, #G_stored#3520, #G_stored#3521, #G_stored#3540, #G_stored#3541, #G_stored#3560, #G_stored#3561, #G_stored#3580, #G_stored#3581, #frontier#3453, #frontier_alt#3466, #frontier_in_dense#3468, #unvisited_alt#3477, #unvisited_in_dense#3479, G, frontier, level, level_idx, nonempty, unvisited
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v34 = Finch.Scalar{false, Bool}(false)
        v35 = 1
    Finch.@finch_kernel function kernel_81fc47b3a1dd4849bb8688785d47a7c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34 .= false
        for v46 = 1:v35
            v34[] |= v0[v46]
        end
        v33 .= false
        v33[] := v34[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v0,v30,v31,v33,v32
    end
end)

# block kernel 95
# arguments: #unvisited_in_dense#3479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#3453_in_dense#3515 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_alt#3512 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#3453_in_dense#3515, #unvisited_in_alt#3512, level
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_212e9775b99c4aeb8e7c2afee01cf715(v0,v1,v2,v3)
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
    local nG0, frontier, level, unvisited, _unvisited_nnz_count_3480, level_idx, nonempty, __unvisited_nnz_count_3480_local_3619, _init_arg_3454, _frontier_3453, _G_T_3456, _G_stored_3458, _G_stored_3459, __G_T_3456_stored_3461, __G_T_3456_stored_3462, _init_arg_3467, _frontier_alt_3466, __frontier_alt_3466_nnz_count_3469, _frontier_in_dense_3468, _init_arg_3478, _unvisited_alt_3477, _unvisited_in_dense_3479, _init_arg_3514, __frontier_3453_alt_3513, ___frontier_3453_alt_3513_nnz_count_3516, __frontier_3453_in_dense_3515, _G_stored_3520, _G_stored_3521, __G_T_3456_stored_3529, __G_T_3456_stored_3532, _G_stored_3540, _G_stored_3541, __G_T_3456_stored_3549, __G_T_3456_stored_3552, _G_stored_3560, _G_stored_3561, __G_T_3456_stored_3569, __G_T_3456_stored_3572, _G_stored_3580, _G_stored_3581, __G_T_3456_stored_3589, __G_T_3456_stored_3592, _level_idx_local_3822, __frontier_alt_3466_size_3483, _unvisited_size_3482, _unvisited_stored_3484, _unvisited_est_3485, _unvisited_use_dense_3481, _unvisited_nnz_delta_4058, __unvisited_nnz_delta_4058_local_4136, _unvisited_stored_3486, _unvisited_size_3487, _unvisited_to_sparse_3488, _unvisited_size_3489, __unvisited_alt_3477_stored_3490, _unvisited_est_3491, __unvisited_nnz_count_3480_local_4521, _unvisited_stored_3492, _unvisited_size_3493, _unvisited_to_sparse_3494, _frontier_stored_3457, _unvisited_stored_3460, _push_pull_cost_3463, _push_pull_cost_3464, _push_pull_condition_3465, ___frontier_3453_alt_3513_size_3518, __frontier_alt_3466_stored_3519, _unvisited_stored_3522, __frontier_3453_est_3523, __frontier_3453_use_dense_3517, ____frontier_3453_alt_3513_nnz_count_3516_local_4995, ___frontier_3453_alt_3513_stored_3524, ___frontier_3453_alt_3513_size_3525, __frontier_3453_to_sparse_3526, ___frontier_3453_alt_3513_size_3528, _unvisited_stored_3530, __frontier_alt_3466_size_3531, __frontier_3453_est_3533, __frontier_3453_use_dense_3527, _short_circuit_5392, ____frontier_3453_alt_3513_nnz_count_3516_local_5472, ___frontier_3453_alt_3513_stored_3534, ___frontier_3453_alt_3513_size_3535, __frontier_3453_to_sparse_3536, _short_circuit_5475, ___frontier_3453_alt_3513_size_3538, __frontier_alt_3466_stored_3539, __unvisited_alt_3477_stored_3542, __frontier_3453_est_3543, __frontier_3453_use_dense_3537, ____frontier_3453_alt_3513_nnz_count_3516_local_6033, ___frontier_3453_alt_3513_stored_3544, ___frontier_3453_alt_3513_size_3545, __frontier_3453_to_sparse_3546, ___frontier_3453_alt_3513_size_3548, __unvisited_alt_3477_stored_3550, __frontier_alt_3466_size_3551, __frontier_3453_est_3553, __frontier_3453_use_dense_3547, _short_circuit_6430, ____frontier_3453_alt_3513_nnz_count_3516_local_6510, ___frontier_3453_alt_3513_stored_3554, ___frontier_3453_alt_3513_size_3555, __frontier_3453_to_sparse_3556, _short_circuit_6513, _level_idx_local_3899, _frontier_size_3497, _frontier_stored_3498, _unvisited_size_3496, _frontier_negated_3499, _unvisited_stored_3500, _unvisited_est_3501, _unvisited_use_dense_3495, _unvisited_nnz_delta_7062, __unvisited_nnz_delta_7062_local_7140, _unvisited_stored_3502, _unvisited_size_3503, _unvisited_to_sparse_3504, _unvisited_size_3505, _frontier_negated_3506, __unvisited_alt_3477_stored_3507, _unvisited_est_3508, __unvisited_nnz_count_3480_local_7604, _unvisited_stored_3509, _unvisited_size_3510, _unvisited_to_sparse_3511, ___frontier_3453_alt_3513_size_3558, _frontier_stored_3559, _unvisited_stored_3562, __frontier_3453_est_3563, __frontier_3453_use_dense_3557, ____frontier_3453_alt_3513_nnz_count_3516_local_8078, ___frontier_3453_alt_3513_stored_3564, ___frontier_3453_alt_3513_size_3565, __frontier_3453_to_sparse_3566, ___frontier_3453_alt_3513_size_3568, _unvisited_stored_3570, _frontier_stored_3571, __frontier_3453_est_3573, __frontier_3453_use_dense_3567, _short_circuit_8475, ____frontier_3453_alt_3513_nnz_count_3516_local_8555, ___frontier_3453_alt_3513_stored_3574, ___frontier_3453_alt_3513_size_3575, __frontier_3453_to_sparse_3576, _short_circuit_8558, ___frontier_3453_alt_3513_size_3578, _frontier_stored_3579, __unvisited_alt_3477_stored_3582, __frontier_3453_est_3583, __frontier_3453_use_dense_3577, ____frontier_3453_alt_3513_nnz_count_3516_local_9116, ___frontier_3453_alt_3513_stored_3584, ___frontier_3453_alt_3513_size_3585, __frontier_3453_to_sparse_3586, ___frontier_3453_alt_3513_size_3588, __unvisited_alt_3477_stored_3590, _frontier_stored_3591, __frontier_3453_est_3593, __frontier_3453_use_dense_3587, _short_circuit_9513, ____frontier_3453_alt_3513_nnz_count_3516_local_9593, ___frontier_3453_alt_3513_stored_3594, ___frontier_3453_alt_3513_size_3595, __frontier_3453_to_sparse_3596, _short_circuit_9596, __frontier_alt_3466_size_3471, __frontier_3453_stored_3472, _frontier_est_3473, _frontier_use_dense_3470, ___frontier_alt_3466_nnz_count_3469_local_10150, __frontier_alt_3466_stored_3474, __frontier_alt_3466_size_3475, _frontier_to_sparse_3476, ___frontier_alt_3466_nnz_count_3469_local_10553, _nonempty_local_10875, _nonempty_local_10958, _unvisited_in_alt_3512
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(nG0[])), Finch.PlusOneVector(Int64[])))
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(nG0[]))), Int(nG0[])))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _unvisited_nnz_count_3480 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_3480 = glam_release!(_unvisited_nnz_count_3480, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _unvisited_nnz_count_3480 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    __unvisited_nnz_count_3480_local_3619 = Finch.Scalar{0, Int64}(0)
    (G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_3480, ) = kernel_b96e4dfcb4884d52b13622b6c3343616(frontier, source, unvisited, G, level, level_idx, nonempty, _unvisited_nnz_count_3480, __unvisited_nnz_count_3480_local_3619, finch_size(unvisited, 0))
    __unvisited_nnz_count_3480_local_3619 = glam_release!(__unvisited_nnz_count_3480_local_3619, glam_args)
    _init_arg_3454 = glam_size(frontier, 0)
    _frontier_3453 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_3454[]))), Int(_init_arg_3454[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_3454[])), Finch.PlusOneVector(Int64[])))
    _init_arg_3454 = glam_release!(_init_arg_3454, glam_args)
    _G_T_3456 = glam_transpose(G, (1, 0,))
    _G_stored_3458 = glam_dimension_size(G, 0)
    _G_stored_3459 = glam_dimension_size(G, 1)
    __G_T_3456_stored_3461 = glam_dimension_size(_G_T_3456, 0)
    __G_T_3456_stored_3462 = glam_dimension_size(_G_T_3456, 1)
    _init_arg_3467 = glam_size(frontier, 0)
    _frontier_alt_3466 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_3467[]))), Int(_init_arg_3467[])))
    _init_arg_3467 = glam_release!(_init_arg_3467, glam_args)
    __frontier_alt_3466_nnz_count_3469 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_3468 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, _G_T_3456, _G_stored_3458, _G_stored_3459, _frontier_3453, _frontier_alt_3466, _frontier_in_dense_3468, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_eb0c2992c2c2461785310fac0262ad19(__G_T_3456_stored_3461, __G_T_3456_stored_3462, _G_T_3456, _G_stored_3458, _G_stored_3459, _frontier_3453, _frontier_alt_3466, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_3468)
    _init_arg_3478 = glam_size(unvisited, 0)
    _unvisited_alt_3477 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_3478[]))), Int(_init_arg_3478[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_3478[])), Finch.PlusOneVector(Int64[])))
    _init_arg_3478 = glam_release!(_init_arg_3478, glam_args)
    _unvisited_in_dense_3479 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, _G_T_3456, _G_stored_3458, _G_stored_3459, _frontier_3453, _frontier_alt_3466, _frontier_in_dense_3468, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_62d24bdde25b43a18babdce5ee84163d(__G_T_3456_stored_3461, __G_T_3456_stored_3462, _G_T_3456, _G_stored_3458, _G_stored_3459, _frontier_3453, _frontier_alt_3466, _frontier_in_dense_3468, _unvisited_alt_3477, G, frontier, level, level_idx, nonempty, unvisited, _unvisited_in_dense_3479)
    _init_arg_3514 = glam_size(_frontier_3453, 0)
    __frontier_3453_alt_3513 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_3514[]))), Int(_init_arg_3514[])))
    _init_arg_3514 = glam_release!(_init_arg_3514, glam_args)
    ___frontier_3453_alt_3513_nnz_count_3516 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_3453_in_dense_3515 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _frontier_3453, _frontier_alt_3466, _frontier_in_dense_3468, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_ee16682802f5475c9d14edc55e817855(__G_T_3456_stored_3461, __G_T_3456_stored_3462, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _frontier_3453, _frontier_alt_3466, _frontier_in_dense_3468, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, nonempty, unvisited, __frontier_3453_in_dense_3515)
    _G_stored_3520 = glam_dimension_size(G, 0)
    _G_stored_3521 = glam_dimension_size(G, 1)
    __G_T_3456_stored_3529 = glam_dimension_size(_G_T_3456, 0)
    __G_T_3456_stored_3532 = glam_dimension_size(_G_T_3456, 1)
    _G_stored_3540 = glam_dimension_size(G, 0)
    _G_stored_3541 = glam_dimension_size(G, 1)
    __G_T_3456_stored_3549 = glam_dimension_size(_G_T_3456, 0)
    __G_T_3456_stored_3552 = glam_dimension_size(_G_T_3456, 1)
    _G_stored_3560 = glam_dimension_size(G, 0)
    _G_stored_3561 = glam_dimension_size(G, 1)
    __G_T_3456_stored_3569 = glam_dimension_size(_G_T_3456, 0)
    __G_T_3456_stored_3572 = glam_dimension_size(_G_T_3456, 1)
    _G_stored_3580 = glam_dimension_size(G, 0)
    _G_stored_3581 = glam_dimension_size(G, 1)
    __G_T_3456_stored_3589 = glam_dimension_size(_G_T_3456, 0)
    __G_T_3456_stored_3592 = glam_dimension_size(_G_T_3456, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_3453_in_dense_3515 = glam_release!(__frontier_3453_in_dense_3515, glam_args)
        if _frontier_in_dense_3468[]
            _frontier_in_dense_3468 = glam_release!(_frontier_in_dense_3468, glam_args)
            _level_idx_local_3822 = Finch.Scalar{0, Int64}(0)
            (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_f901a037021d4084936731cff927479f(level, _frontier_alt_3466, level_idx, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, unvisited, _level_idx_local_3822, finch_size(level, 0))
            _level_idx_local_3822 = glam_release!(_level_idx_local_3822, glam_args)
            __frontier_alt_3466_size_3483 = glam_size(_frontier_alt_3466, 0)
            if _unvisited_in_dense_3479[]
                _unvisited_in_dense_3479 = glam_release!(_unvisited_in_dense_3479, glam_args)
                _unvisited_size_3482 = glam_size(unvisited, 0)
                _unvisited_stored_3484 = glam_nnz(unvisited, _unvisited_nnz_count_3480, 0)
                _unvisited_est_3485 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_3481 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_use_dense_3481, G, frontier, level, level_idx, unvisited, ) = kernel_594bd7daebe74546829f9f5f41fc6242(_unvisited_stored_3484, __frontier_alt_3466_size_3483, _unvisited_size_3482, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, G, frontier, level, level_idx, unvisited, _unvisited_est_3485, _unvisited_use_dense_3481)
                __frontier_alt_3466_size_3483 = glam_release!(__frontier_alt_3466_size_3483, glam_args)
                _unvisited_est_3485 = glam_release!(_unvisited_est_3485, glam_args)
                _unvisited_size_3482 = glam_release!(_unvisited_size_3482, glam_args)
                _unvisited_stored_3484 = glam_release!(_unvisited_stored_3484, glam_args)
                if _unvisited_use_dense_3481[]
                    _unvisited_nnz_delta_4058 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __unvisited_nnz_delta_4058_local_4136 = Finch.Scalar{0, Int64}(0)
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_3480, ) = kernel_3b4f71695e8b443f96ae84f59fc5ec41(unvisited, _frontier_alt_3466, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _unvisited_alt_3477, G, frontier, level, level_idx, _unvisited_nnz_count_3480, _unvisited_nnz_delta_4058, __unvisited_nnz_delta_4058_local_4136, finch_size(unvisited, 0))
                    __unvisited_nnz_delta_4058_local_4136 = glam_release!(__unvisited_nnz_delta_4058_local_4136, glam_args)
                    _unvisited_nnz_delta_4058 = glam_release!(_unvisited_nnz_delta_4058, glam_args)
                    _unvisited_use_dense_3481 = glam_release!(_unvisited_use_dense_3481, glam_args)
                    _unvisited_stored_3486 = glam_nnz(unvisited, _unvisited_nnz_count_3480, 0)
                    _unvisited_size_3487 = glam_size(unvisited, 0)
                    _unvisited_use_dense_3481 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_3488 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_to_sparse_3488, _unvisited_use_dense_3481, G, frontier, level, level_idx, unvisited, ) = kernel_7428b2d80ea644eeaac7422db25aa4fd(_unvisited_stored_3486, _unvisited_size_3487, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_3481, _unvisited_to_sparse_3488)
                    _unvisited_size_3487 = glam_release!(_unvisited_size_3487, glam_args)
                    _unvisited_stored_3486 = glam_release!(_unvisited_stored_3486, glam_args)
                    if _unvisited_to_sparse_3488[]
                        _unvisited_to_sparse_3488 = glam_release!(_unvisited_to_sparse_3488, glam_args)
                        _unvisited_alt_3477 = glam_release!(_unvisited_alt_3477, glam_args)
                        _unvisited_alt_3477 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_use_dense_3481, G, frontier, level, level_idx, unvisited, ) = kernel_42c8521da6dc4542a258aac236fa6b59(unvisited, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_use_dense_3481, G, frontier, level, level_idx, _unvisited_alt_3477, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_3488 = glam_release!(_unvisited_to_sparse_3488, glam_args)
                    end
                else
                    _unvisited_alt_3477 = glam_release!(_unvisited_alt_3477, glam_args)
                    _unvisited_alt_3477 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_use_dense_3481, G, frontier, level, level_idx, unvisited, ) = kernel_ebe07a3943f141ccaca030558c6a6442(unvisited, _frontier_alt_3466, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _unvisited_use_dense_3481, G, frontier, level, level_idx, _unvisited_alt_3477, finch_size(unvisited, 0))
                end
            else
                _unvisited_in_dense_3479 = glam_release!(_unvisited_in_dense_3479, glam_args)
                _unvisited_size_3489 = glam_size(unvisited, 0)
                __unvisited_alt_3477_stored_3490 = glam_dimension_size(_unvisited_alt_3477, 0)
                _unvisited_est_3491 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_3481 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_use_dense_3481, G, frontier, level, level_idx, unvisited, ) = kernel_594bd7daebe74546829f9f5f41fc6242(__unvisited_alt_3477_stored_3490, __frontier_alt_3466_size_3483, _unvisited_size_3489, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, G, frontier, level, level_idx, unvisited, _unvisited_est_3491, _unvisited_use_dense_3481)
                __frontier_alt_3466_size_3483 = glam_release!(__frontier_alt_3466_size_3483, glam_args)
                __unvisited_alt_3477_stored_3490 = glam_release!(__unvisited_alt_3477_stored_3490, glam_args)
                _unvisited_est_3491 = glam_release!(_unvisited_est_3491, glam_args)
                _unvisited_size_3489 = glam_release!(_unvisited_size_3489, glam_args)
                if _unvisited_use_dense_3481[]
                    _unvisited_nnz_count_3480 = glam_release!(_unvisited_nnz_count_3480, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_unvisited_alt_3477, 0), ))
                    _unvisited_nnz_count_3480 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __unvisited_nnz_count_3480_local_4521 = Finch.Scalar{0, Int64}(0)
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_3480, ) = kernel_266795e61fa74492bd9e79cb7a0ba25b(_unvisited_alt_3477, _frontier_alt_3466, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_3480, __unvisited_nnz_count_3480_local_4521, finch_size(_unvisited_alt_3477, 0))
                    __unvisited_nnz_count_3480_local_4521 = glam_release!(__unvisited_nnz_count_3480_local_4521, glam_args)
                    _unvisited_use_dense_3481 = glam_release!(_unvisited_use_dense_3481, glam_args)
                    _unvisited_stored_3492 = glam_nnz(unvisited, _unvisited_nnz_count_3480, 0)
                    _unvisited_size_3493 = glam_size(unvisited, 0)
                    _unvisited_use_dense_3481 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_3494 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_to_sparse_3494, _unvisited_use_dense_3481, G, frontier, level, level_idx, unvisited, ) = kernel_7428b2d80ea644eeaac7422db25aa4fd(_unvisited_stored_3492, _unvisited_size_3493, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_3481, _unvisited_to_sparse_3494)
                    _unvisited_size_3493 = glam_release!(_unvisited_size_3493, glam_args)
                    _unvisited_stored_3492 = glam_release!(_unvisited_stored_3492, glam_args)
                    if _unvisited_to_sparse_3494[]
                        _unvisited_to_sparse_3494 = glam_release!(_unvisited_to_sparse_3494, glam_args)
                        _unvisited_alt_3477 = glam_release!(_unvisited_alt_3477, glam_args)
                        _unvisited_alt_3477 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_use_dense_3481, G, frontier, level, level_idx, unvisited, ) = kernel_42c8521da6dc4542a258aac236fa6b59(unvisited, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_use_dense_3481, G, frontier, level, level_idx, _unvisited_alt_3477, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_3494 = glam_release!(_unvisited_to_sparse_3494, glam_args)
                    end
                else
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_use_dense_3481, G, frontier, level, level_idx, unvisited, ) = kernel_ce07376d2d80460c992e8761f0b6b802(_unvisited_alt_3477, _frontier_alt_3466, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _unvisited_use_dense_3481, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_3477, 0))
                end
            end
            _unvisited_in_dense_3479 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, _unvisited_use_dense_3481, G, frontier, level, level_idx, unvisited, ) = kernel_072a8fbdb942416f9eb4737f40d6f38c(_unvisited_use_dense_3481, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_3479)
            _frontier_stored_3457 = glam_nnz(_frontier_alt_3466, __frontier_alt_3466_nnz_count_3469, 0)
            if _unvisited_use_dense_3481[]
                _unvisited_use_dense_3481 = glam_release!(_unvisited_use_dense_3481, glam_args)
                _unvisited_stored_3460 = glam_nnz(unvisited, _unvisited_nnz_count_3480, 0)
                _push_pull_cost_3463 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_3464 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_3465 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _push_pull_condition_3465, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_359c60c08c2f46f9bd94c16763647907(_frontier_stored_3457, _G_stored_3458, _G_stored_3459, _unvisited_stored_3460, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _push_pull_cost_3463, _push_pull_cost_3464, _push_pull_condition_3465)
                _frontier_stored_3457 = glam_release!(_frontier_stored_3457, glam_args)
                _push_pull_cost_3463 = glam_release!(_push_pull_cost_3463, glam_args)
                _push_pull_cost_3464 = glam_release!(_push_pull_cost_3464, glam_args)
                _unvisited_stored_3460 = glam_release!(_unvisited_stored_3460, glam_args)
                if _push_pull_condition_3465[]
                    _push_pull_condition_3465 = glam_release!(_push_pull_condition_3465, glam_args)
                    ___frontier_3453_alt_3513_size_3518 = glam_size(__frontier_3453_alt_3513, 0)
                    __frontier_alt_3466_stored_3519 = glam_nnz(_frontier_alt_3466, __frontier_alt_3466_nnz_count_3469, 0)
                    _unvisited_stored_3522 = glam_nnz(unvisited, _unvisited_nnz_count_3480, 0)
                    __frontier_3453_est_3523 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_3453_use_dense_3517 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3517, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_0a0bea5719e7466a896409d46d5130f7(__frontier_alt_3466_stored_3519, _G_stored_3520, _G_stored_3521, _unvisited_stored_3522, ___frontier_3453_alt_3513_size_3518, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_est_3523, __frontier_3453_use_dense_3517)
                    ___frontier_3453_alt_3513_size_3518 = glam_release!(___frontier_3453_alt_3513_size_3518, glam_args)
                    __frontier_3453_est_3523 = glam_release!(__frontier_3453_est_3523, glam_args)
                    __frontier_alt_3466_stored_3519 = glam_release!(__frontier_alt_3466_stored_3519, glam_args)
                    _unvisited_stored_3522 = glam_release!(_unvisited_stored_3522, glam_args)
                    if __frontier_3453_use_dense_3517[]
                        ___frontier_3453_alt_3513_nnz_count_3516 = glam_release!(___frontier_3453_alt_3513_nnz_count_3516, glam_args)
                        __frontier_3453_alt_3513 = glam_release!(__frontier_3453_alt_3513, glam_args)
                        __frontier_3453_alt_3513 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_3453_alt_3513_nnz_count_3516 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        ____frontier_3453_alt_3513_nnz_count_3516_local_4995 = Finch.Scalar{0, Int64}(0)
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ___frontier_3453_alt_3513_nnz_count_3516, ) = kernel_cb08af25b0b5420c8fc3818276177fb4(_frontier_alt_3466, G, unvisited, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _unvisited_alt_3477, _unvisited_in_dense_3479, frontier, level, level_idx, __frontier_3453_alt_3513, ___frontier_3453_alt_3513_nnz_count_3516, ____frontier_3453_alt_3513_nnz_count_3516_local_4995, finch_size(_frontier_alt_3466, 0), finch_size(G, 1))
                        ____frontier_3453_alt_3513_nnz_count_3516_local_4995 = glam_release!(____frontier_3453_alt_3513_nnz_count_3516_local_4995, glam_args)
                        __frontier_3453_use_dense_3517 = glam_release!(__frontier_3453_use_dense_3517, glam_args)
                        ___frontier_3453_alt_3513_stored_3524 = glam_nnz(__frontier_3453_alt_3513, ___frontier_3453_alt_3513_nnz_count_3516, 0)
                        ___frontier_3453_alt_3513_size_3525 = glam_size(__frontier_3453_alt_3513, 0)
                        __frontier_3453_use_dense_3517 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_3453_to_sparse_3526 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_to_sparse_3526, __frontier_3453_use_dense_3517, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_7ff391cdc5734da68c5e39a4bbebea31(___frontier_3453_alt_3513_stored_3524, ___frontier_3453_alt_3513_size_3525, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_use_dense_3517, __frontier_3453_to_sparse_3526)
                        ___frontier_3453_alt_3513_size_3525 = glam_release!(___frontier_3453_alt_3513_size_3525, glam_args)
                        ___frontier_3453_alt_3513_stored_3524 = glam_release!(___frontier_3453_alt_3513_stored_3524, glam_args)
                        if __frontier_3453_to_sparse_3526[]
                            __frontier_3453_to_sparse_3526 = glam_release!(__frontier_3453_to_sparse_3526, glam_args)
                            _frontier_3453 = glam_release!(_frontier_3453, glam_args)
                            _frontier_3453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_3453_alt_3513, 0), ))
                            (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3517, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_c35651e97f3548099fa31b8accc8cc0d(__frontier_3453_alt_3513, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_use_dense_3517, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _frontier_3453, finch_size(__frontier_3453_alt_3513, 0))
                        else
                            __frontier_3453_to_sparse_3526 = glam_release!(__frontier_3453_to_sparse_3526, glam_args)
                        end
                    else
                        _frontier_3453 = glam_release!(_frontier_3453, glam_args)
                        _frontier_3453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3517, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_ae1431e0038241e49fc60fa2a1b73c74(_frontier_alt_3466, G, unvisited, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3517, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _unvisited_alt_3477, _unvisited_in_dense_3479, frontier, level, level_idx, _frontier_3453, finch_size(_frontier_alt_3466, 0), finch_size(G, 1))
                    end
                    __frontier_3453_in_dense_3515 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_9399c4fd5e6841fdbcae3b6dfaef95b1(__frontier_3453_use_dense_3517, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_in_dense_3515)
                    __frontier_3453_use_dense_3517 = glam_release!(__frontier_3453_use_dense_3517, glam_args)
                else
                    _push_pull_condition_3465 = glam_release!(_push_pull_condition_3465, glam_args)
                    ___frontier_3453_alt_3513_size_3528 = glam_size(__frontier_3453_alt_3513, 0)
                    _unvisited_stored_3530 = glam_nnz(unvisited, _unvisited_nnz_count_3480, 0)
                    __frontier_alt_3466_size_3531 = glam_size(_frontier_alt_3466, 0)
                    __frontier_3453_est_3533 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_3453_use_dense_3527 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3527, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_2297f9d8a9d1440da98f39336fe7b67f(__G_T_3456_stored_3529, _unvisited_stored_3530, __frontier_alt_3466_size_3531, __G_T_3456_stored_3532, ___frontier_3453_alt_3513_size_3528, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_est_3533, __frontier_3453_use_dense_3527)
                    ___frontier_3453_alt_3513_size_3528 = glam_release!(___frontier_3453_alt_3513_size_3528, glam_args)
                    __frontier_3453_est_3533 = glam_release!(__frontier_3453_est_3533, glam_args)
                    __frontier_alt_3466_size_3531 = glam_release!(__frontier_alt_3466_size_3531, glam_args)
                    _unvisited_stored_3530 = glam_release!(_unvisited_stored_3530, glam_args)
                    if __frontier_3453_use_dense_3527[]
                        ___frontier_3453_alt_3513_nnz_count_3516 = glam_release!(___frontier_3453_alt_3513_nnz_count_3516, glam_args)
                        __frontier_3453_alt_3513 = glam_release!(__frontier_3453_alt_3513, glam_args)
                        __frontier_3453_alt_3513 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_3456, 0), ))
                        ___frontier_3453_alt_3513_nnz_count_3516 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_5392 = Finch.ShortCircuitScalar{false, Bool}()
                        ____frontier_3453_alt_3513_nnz_count_3516_local_5472 = Finch.Scalar{0, Int64}(0)
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ___frontier_3453_alt_3513_nnz_count_3516, ) = kernel_650e6c4ba2e149ac93504e0203252ea2(_frontier_alt_3466, _G_T_3456, unvisited, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, __frontier_3453_alt_3513, ___frontier_3453_alt_3513_nnz_count_3516, _short_circuit_5392, ____frontier_3453_alt_3513_nnz_count_3516_local_5472, finch_size(_frontier_alt_3466, 0), finch_size(_G_T_3456, 0))
                        ____frontier_3453_alt_3513_nnz_count_3516_local_5472 = glam_release!(____frontier_3453_alt_3513_nnz_count_3516_local_5472, glam_args)
                        __frontier_3453_use_dense_3527 = glam_release!(__frontier_3453_use_dense_3527, glam_args)
                        _short_circuit_5392 = glam_release!(_short_circuit_5392, glam_args)
                        ___frontier_3453_alt_3513_stored_3534 = glam_nnz(__frontier_3453_alt_3513, ___frontier_3453_alt_3513_nnz_count_3516, 0)
                        ___frontier_3453_alt_3513_size_3535 = glam_size(__frontier_3453_alt_3513, 0)
                        __frontier_3453_use_dense_3527 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_3453_to_sparse_3536 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_to_sparse_3536, __frontier_3453_use_dense_3527, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_7ff391cdc5734da68c5e39a4bbebea31(___frontier_3453_alt_3513_stored_3534, ___frontier_3453_alt_3513_size_3535, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_use_dense_3527, __frontier_3453_to_sparse_3536)
                        ___frontier_3453_alt_3513_size_3535 = glam_release!(___frontier_3453_alt_3513_size_3535, glam_args)
                        ___frontier_3453_alt_3513_stored_3534 = glam_release!(___frontier_3453_alt_3513_stored_3534, glam_args)
                        if __frontier_3453_to_sparse_3536[]
                            __frontier_3453_to_sparse_3536 = glam_release!(__frontier_3453_to_sparse_3536, glam_args)
                            _frontier_3453 = glam_release!(_frontier_3453, glam_args)
                            _frontier_3453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_3453_alt_3513, 0), ))
                            (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3527, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_c35651e97f3548099fa31b8accc8cc0d(__frontier_3453_alt_3513, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_use_dense_3527, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _frontier_3453, finch_size(__frontier_3453_alt_3513, 0))
                        else
                            __frontier_3453_to_sparse_3536 = glam_release!(__frontier_3453_to_sparse_3536, glam_args)
                        end
                    else
                        _frontier_3453 = glam_release!(_frontier_3453, glam_args)
                        _frontier_3453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_3456, 0), ))
                        _short_circuit_5475 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3527, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_5a73ca1529664aa7aa92ecf4e600674d(_frontier_alt_3466, _G_T_3456, unvisited, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3527, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, _frontier_3453, _short_circuit_5475, finch_size(_frontier_alt_3466, 0), finch_size(_G_T_3456, 0))
                        _short_circuit_5475 = glam_release!(_short_circuit_5475, glam_args)
                    end
                    __frontier_3453_in_dense_3515 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_9399c4fd5e6841fdbcae3b6dfaef95b1(__frontier_3453_use_dense_3527, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_in_dense_3515)
                    __frontier_3453_use_dense_3527 = glam_release!(__frontier_3453_use_dense_3527, glam_args)
                end
            else
                _unvisited_use_dense_3481 = glam_release!(_unvisited_use_dense_3481, glam_args)
                _unvisited_stored_3460 = glam_dimension_size(_unvisited_alt_3477, 0)
                _push_pull_cost_3463 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_3464 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_3465 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _push_pull_condition_3465, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_359c60c08c2f46f9bd94c16763647907(_frontier_stored_3457, _G_stored_3458, _G_stored_3459, _unvisited_stored_3460, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _push_pull_cost_3463, _push_pull_cost_3464, _push_pull_condition_3465)
                _frontier_stored_3457 = glam_release!(_frontier_stored_3457, glam_args)
                _push_pull_cost_3463 = glam_release!(_push_pull_cost_3463, glam_args)
                _push_pull_cost_3464 = glam_release!(_push_pull_cost_3464, glam_args)
                _unvisited_stored_3460 = glam_release!(_unvisited_stored_3460, glam_args)
                if _push_pull_condition_3465[]
                    _push_pull_condition_3465 = glam_release!(_push_pull_condition_3465, glam_args)
                    ___frontier_3453_alt_3513_size_3538 = glam_size(__frontier_3453_alt_3513, 0)
                    __frontier_alt_3466_stored_3539 = glam_nnz(_frontier_alt_3466, __frontier_alt_3466_nnz_count_3469, 0)
                    __unvisited_alt_3477_stored_3542 = glam_dimension_size(_unvisited_alt_3477, 0)
                    __frontier_3453_est_3543 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_3453_use_dense_3537 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3537, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_095fa3831caa493b86184299d901fdb0(__frontier_alt_3466_stored_3539, _G_stored_3540, _G_stored_3541, __unvisited_alt_3477_stored_3542, ___frontier_3453_alt_3513_size_3538, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_est_3543, __frontier_3453_use_dense_3537)
                    ___frontier_3453_alt_3513_size_3538 = glam_release!(___frontier_3453_alt_3513_size_3538, glam_args)
                    __frontier_3453_est_3543 = glam_release!(__frontier_3453_est_3543, glam_args)
                    __frontier_alt_3466_stored_3539 = glam_release!(__frontier_alt_3466_stored_3539, glam_args)
                    __unvisited_alt_3477_stored_3542 = glam_release!(__unvisited_alt_3477_stored_3542, glam_args)
                    if __frontier_3453_use_dense_3537[]
                        ___frontier_3453_alt_3513_nnz_count_3516 = glam_release!(___frontier_3453_alt_3513_nnz_count_3516, glam_args)
                        __frontier_3453_alt_3513 = glam_release!(__frontier_3453_alt_3513, glam_args)
                        __frontier_3453_alt_3513 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_3453_alt_3513_nnz_count_3516 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        ____frontier_3453_alt_3513_nnz_count_3516_local_6033 = Finch.Scalar{0, Int64}(0)
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ___frontier_3453_alt_3513_nnz_count_3516, ) = kernel_a038a5a4f2354153aa4b30fd3cbb483c(_frontier_alt_3466, G, _unvisited_alt_3477, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _unvisited_in_dense_3479, frontier, level, level_idx, unvisited, __frontier_3453_alt_3513, ___frontier_3453_alt_3513_nnz_count_3516, ____frontier_3453_alt_3513_nnz_count_3516_local_6033, finch_size(_frontier_alt_3466, 0), finch_size(G, 1))
                        ____frontier_3453_alt_3513_nnz_count_3516_local_6033 = glam_release!(____frontier_3453_alt_3513_nnz_count_3516_local_6033, glam_args)
                        __frontier_3453_use_dense_3537 = glam_release!(__frontier_3453_use_dense_3537, glam_args)
                        ___frontier_3453_alt_3513_stored_3544 = glam_nnz(__frontier_3453_alt_3513, ___frontier_3453_alt_3513_nnz_count_3516, 0)
                        ___frontier_3453_alt_3513_size_3545 = glam_size(__frontier_3453_alt_3513, 0)
                        __frontier_3453_use_dense_3537 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_3453_to_sparse_3546 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_to_sparse_3546, __frontier_3453_use_dense_3537, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_7ff391cdc5734da68c5e39a4bbebea31(___frontier_3453_alt_3513_stored_3544, ___frontier_3453_alt_3513_size_3545, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_use_dense_3537, __frontier_3453_to_sparse_3546)
                        ___frontier_3453_alt_3513_size_3545 = glam_release!(___frontier_3453_alt_3513_size_3545, glam_args)
                        ___frontier_3453_alt_3513_stored_3544 = glam_release!(___frontier_3453_alt_3513_stored_3544, glam_args)
                        if __frontier_3453_to_sparse_3546[]
                            __frontier_3453_to_sparse_3546 = glam_release!(__frontier_3453_to_sparse_3546, glam_args)
                            _frontier_3453 = glam_release!(_frontier_3453, glam_args)
                            _frontier_3453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_3453_alt_3513, 0), ))
                            (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3537, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_c35651e97f3548099fa31b8accc8cc0d(__frontier_3453_alt_3513, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_use_dense_3537, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _frontier_3453, finch_size(__frontier_3453_alt_3513, 0))
                        else
                            __frontier_3453_to_sparse_3546 = glam_release!(__frontier_3453_to_sparse_3546, glam_args)
                        end
                    else
                        _frontier_3453 = glam_release!(_frontier_3453, glam_args)
                        _frontier_3453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3537, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_efcf0d32816e4dc3983c9b9133da38df(_frontier_alt_3466, G, _unvisited_alt_3477, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3537, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _unvisited_in_dense_3479, frontier, level, level_idx, unvisited, _frontier_3453, finch_size(_frontier_alt_3466, 0), finch_size(G, 1))
                    end
                    __frontier_3453_in_dense_3515 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_9399c4fd5e6841fdbcae3b6dfaef95b1(__frontier_3453_use_dense_3537, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_in_dense_3515)
                    __frontier_3453_use_dense_3537 = glam_release!(__frontier_3453_use_dense_3537, glam_args)
                else
                    _push_pull_condition_3465 = glam_release!(_push_pull_condition_3465, glam_args)
                    ___frontier_3453_alt_3513_size_3548 = glam_size(__frontier_3453_alt_3513, 0)
                    __unvisited_alt_3477_stored_3550 = glam_dimension_size(_unvisited_alt_3477, 0)
                    __frontier_alt_3466_size_3551 = glam_size(_frontier_alt_3466, 0)
                    __frontier_3453_est_3553 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_3453_use_dense_3547 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3547, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_0d7a2b14c75046e183f85f0a6faef8de(__G_T_3456_stored_3549, __unvisited_alt_3477_stored_3550, __frontier_alt_3466_size_3551, __G_T_3456_stored_3552, ___frontier_3453_alt_3513_size_3548, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_est_3553, __frontier_3453_use_dense_3547)
                    ___frontier_3453_alt_3513_size_3548 = glam_release!(___frontier_3453_alt_3513_size_3548, glam_args)
                    __frontier_3453_est_3553 = glam_release!(__frontier_3453_est_3553, glam_args)
                    __frontier_alt_3466_size_3551 = glam_release!(__frontier_alt_3466_size_3551, glam_args)
                    __unvisited_alt_3477_stored_3550 = glam_release!(__unvisited_alt_3477_stored_3550, glam_args)
                    if __frontier_3453_use_dense_3547[]
                        ___frontier_3453_alt_3513_nnz_count_3516 = glam_release!(___frontier_3453_alt_3513_nnz_count_3516, glam_args)
                        __frontier_3453_alt_3513 = glam_release!(__frontier_3453_alt_3513, glam_args)
                        __frontier_3453_alt_3513 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_3456, 0), ))
                        ___frontier_3453_alt_3513_nnz_count_3516 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_6430 = Finch.ShortCircuitScalar{false, Bool}()
                        ____frontier_3453_alt_3513_nnz_count_3516_local_6510 = Finch.Scalar{0, Int64}(0)
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ___frontier_3453_alt_3513_nnz_count_3516, ) = kernel_141c480585f847848e0a5607c0a69418(_frontier_alt_3466, _G_T_3456, _unvisited_alt_3477, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_alt_3513, ___frontier_3453_alt_3513_nnz_count_3516, _short_circuit_6430, ____frontier_3453_alt_3513_nnz_count_3516_local_6510, finch_size(_frontier_alt_3466, 0), finch_size(_G_T_3456, 0))
                        ____frontier_3453_alt_3513_nnz_count_3516_local_6510 = glam_release!(____frontier_3453_alt_3513_nnz_count_3516_local_6510, glam_args)
                        __frontier_3453_use_dense_3547 = glam_release!(__frontier_3453_use_dense_3547, glam_args)
                        _short_circuit_6430 = glam_release!(_short_circuit_6430, glam_args)
                        ___frontier_3453_alt_3513_stored_3554 = glam_nnz(__frontier_3453_alt_3513, ___frontier_3453_alt_3513_nnz_count_3516, 0)
                        ___frontier_3453_alt_3513_size_3555 = glam_size(__frontier_3453_alt_3513, 0)
                        __frontier_3453_use_dense_3547 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_3453_to_sparse_3556 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_to_sparse_3556, __frontier_3453_use_dense_3547, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_7ff391cdc5734da68c5e39a4bbebea31(___frontier_3453_alt_3513_stored_3554, ___frontier_3453_alt_3513_size_3555, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_use_dense_3547, __frontier_3453_to_sparse_3556)
                        ___frontier_3453_alt_3513_size_3555 = glam_release!(___frontier_3453_alt_3513_size_3555, glam_args)
                        ___frontier_3453_alt_3513_stored_3554 = glam_release!(___frontier_3453_alt_3513_stored_3554, glam_args)
                        if __frontier_3453_to_sparse_3556[]
                            __frontier_3453_to_sparse_3556 = glam_release!(__frontier_3453_to_sparse_3556, glam_args)
                            _frontier_3453 = glam_release!(_frontier_3453, glam_args)
                            _frontier_3453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_3453_alt_3513, 0), ))
                            (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3547, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_c35651e97f3548099fa31b8accc8cc0d(__frontier_3453_alt_3513, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_use_dense_3547, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _frontier_3453, finch_size(__frontier_3453_alt_3513, 0))
                        else
                            __frontier_3453_to_sparse_3556 = glam_release!(__frontier_3453_to_sparse_3556, glam_args)
                        end
                    else
                        _frontier_3453 = glam_release!(_frontier_3453, glam_args)
                        _frontier_3453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_3456, 0), ))
                        _short_circuit_6513 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3547, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_b38fa61b6373487a906dd14c9464e65f(_frontier_alt_3466, _G_T_3456, _unvisited_alt_3477, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3547, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _frontier_3453, _short_circuit_6513, finch_size(_frontier_alt_3466, 0), finch_size(_G_T_3456, 0))
                        _short_circuit_6513 = glam_release!(_short_circuit_6513, glam_args)
                    end
                    __frontier_3453_in_dense_3515 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_9399c4fd5e6841fdbcae3b6dfaef95b1(__frontier_3453_use_dense_3547, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_in_dense_3515)
                    __frontier_3453_use_dense_3547 = glam_release!(__frontier_3453_use_dense_3547, glam_args)
                end
            end
        else
            _frontier_in_dense_3468 = glam_release!(_frontier_in_dense_3468, glam_args)
            _level_idx_local_3899 = Finch.Scalar{0, Int64}(0)
            (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_05bebd5ad92c4e7aa0e3f428a97bfe93(level, frontier, level_idx, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, unvisited, _level_idx_local_3899, finch_size(level, 0))
            _level_idx_local_3899 = glam_release!(_level_idx_local_3899, glam_args)
            _frontier_size_3497 = glam_size(frontier, 0)
            _frontier_stored_3498 = glam_dimension_size(frontier, 0)
            if _unvisited_in_dense_3479[]
                _unvisited_in_dense_3479 = glam_release!(_unvisited_in_dense_3479, glam_args)
                _unvisited_size_3496 = glam_size(unvisited, 0)
                _frontier_negated_3499 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _frontier_negated_3499, _unvisited_alt_3477, _unvisited_size_3496, G, frontier, level, level_idx, unvisited, ) = kernel_8d1adb1093634edf8ce315ea3e8a1a82(_frontier_size_3497, _frontier_stored_3498, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_size_3496, G, frontier, level, level_idx, unvisited, _frontier_negated_3499)
                _frontier_size_3497 = glam_release!(_frontier_size_3497, glam_args)
                _frontier_stored_3498 = glam_release!(_frontier_stored_3498, glam_args)
                _unvisited_stored_3500 = glam_nnz(unvisited, _unvisited_nnz_count_3480, 0)
                _unvisited_est_3501 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_3495 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_use_dense_3495, G, frontier, level, level_idx, unvisited, ) = kernel_d5298828b95940d59b35b051fcab1be5(_unvisited_stored_3500, _frontier_negated_3499, _unvisited_size_3496, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, G, frontier, level, level_idx, unvisited, _unvisited_est_3501, _unvisited_use_dense_3495)
                _frontier_negated_3499 = glam_release!(_frontier_negated_3499, glam_args)
                _unvisited_est_3501 = glam_release!(_unvisited_est_3501, glam_args)
                _unvisited_size_3496 = glam_release!(_unvisited_size_3496, glam_args)
                _unvisited_stored_3500 = glam_release!(_unvisited_stored_3500, glam_args)
                if _unvisited_use_dense_3495[]
                    _unvisited_nnz_delta_7062 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __unvisited_nnz_delta_7062_local_7140 = Finch.Scalar{0, Int64}(0)
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_3480, ) = kernel_8d48394a731344ffa42bd34a85800cdc(unvisited, frontier, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, G, level, level_idx, _unvisited_nnz_count_3480, _unvisited_nnz_delta_7062, __unvisited_nnz_delta_7062_local_7140, finch_size(unvisited, 0))
                    __unvisited_nnz_delta_7062_local_7140 = glam_release!(__unvisited_nnz_delta_7062_local_7140, glam_args)
                    _unvisited_nnz_delta_7062 = glam_release!(_unvisited_nnz_delta_7062, glam_args)
                    _unvisited_use_dense_3495 = glam_release!(_unvisited_use_dense_3495, glam_args)
                    _unvisited_stored_3502 = glam_nnz(unvisited, _unvisited_nnz_count_3480, 0)
                    _unvisited_size_3503 = glam_size(unvisited, 0)
                    _unvisited_use_dense_3495 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_3504 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_to_sparse_3504, _unvisited_use_dense_3495, G, frontier, level, level_idx, unvisited, ) = kernel_7428b2d80ea644eeaac7422db25aa4fd(_unvisited_stored_3502, _unvisited_size_3503, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_3495, _unvisited_to_sparse_3504)
                    _unvisited_size_3503 = glam_release!(_unvisited_size_3503, glam_args)
                    _unvisited_stored_3502 = glam_release!(_unvisited_stored_3502, glam_args)
                    if _unvisited_to_sparse_3504[]
                        _unvisited_to_sparse_3504 = glam_release!(_unvisited_to_sparse_3504, glam_args)
                        _unvisited_alt_3477 = glam_release!(_unvisited_alt_3477, glam_args)
                        _unvisited_alt_3477 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_use_dense_3495, G, frontier, level, level_idx, unvisited, ) = kernel_42c8521da6dc4542a258aac236fa6b59(unvisited, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_use_dense_3495, G, frontier, level, level_idx, _unvisited_alt_3477, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_3504 = glam_release!(_unvisited_to_sparse_3504, glam_args)
                    end
                else
                    _unvisited_alt_3477 = glam_release!(_unvisited_alt_3477, glam_args)
                    _unvisited_alt_3477 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_use_dense_3495, G, frontier, level, level_idx, unvisited, ) = kernel_192dd85fa4d44d72b47086e315b68941(unvisited, frontier, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_use_dense_3495, G, level, level_idx, _unvisited_alt_3477, finch_size(unvisited, 0))
                end
            else
                _unvisited_in_dense_3479 = glam_release!(_unvisited_in_dense_3479, glam_args)
                _unvisited_size_3505 = glam_size(unvisited, 0)
                _frontier_negated_3506 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _frontier_negated_3506, _unvisited_alt_3477, _unvisited_size_3505, G, frontier, level, level_idx, unvisited, ) = kernel_8d1adb1093634edf8ce315ea3e8a1a82(_frontier_size_3497, _frontier_stored_3498, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_size_3505, G, frontier, level, level_idx, unvisited, _frontier_negated_3506)
                _frontier_size_3497 = glam_release!(_frontier_size_3497, glam_args)
                _frontier_stored_3498 = glam_release!(_frontier_stored_3498, glam_args)
                __unvisited_alt_3477_stored_3507 = glam_dimension_size(_unvisited_alt_3477, 0)
                _unvisited_est_3508 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_3495 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_use_dense_3495, G, frontier, level, level_idx, unvisited, ) = kernel_d5298828b95940d59b35b051fcab1be5(__unvisited_alt_3477_stored_3507, _frontier_negated_3506, _unvisited_size_3505, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, G, frontier, level, level_idx, unvisited, _unvisited_est_3508, _unvisited_use_dense_3495)
                __unvisited_alt_3477_stored_3507 = glam_release!(__unvisited_alt_3477_stored_3507, glam_args)
                _frontier_negated_3506 = glam_release!(_frontier_negated_3506, glam_args)
                _unvisited_est_3508 = glam_release!(_unvisited_est_3508, glam_args)
                _unvisited_size_3505 = glam_release!(_unvisited_size_3505, glam_args)
                if _unvisited_use_dense_3495[]
                    _unvisited_nnz_count_3480 = glam_release!(_unvisited_nnz_count_3480, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_unvisited_alt_3477, 0), ))
                    _unvisited_nnz_count_3480 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __unvisited_nnz_count_3480_local_7604 = Finch.Scalar{0, Int64}(0)
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_3480, ) = kernel_9ffaec77832c4af39e5680f43db945ee(_unvisited_alt_3477, frontier, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, G, level, level_idx, unvisited, _unvisited_nnz_count_3480, __unvisited_nnz_count_3480_local_7604, finch_size(_unvisited_alt_3477, 0))
                    __unvisited_nnz_count_3480_local_7604 = glam_release!(__unvisited_nnz_count_3480_local_7604, glam_args)
                    _unvisited_use_dense_3495 = glam_release!(_unvisited_use_dense_3495, glam_args)
                    _unvisited_stored_3509 = glam_nnz(unvisited, _unvisited_nnz_count_3480, 0)
                    _unvisited_size_3510 = glam_size(unvisited, 0)
                    _unvisited_use_dense_3495 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_3511 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_to_sparse_3511, _unvisited_use_dense_3495, G, frontier, level, level_idx, unvisited, ) = kernel_7428b2d80ea644eeaac7422db25aa4fd(_unvisited_stored_3509, _unvisited_size_3510, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_3495, _unvisited_to_sparse_3511)
                    _unvisited_size_3510 = glam_release!(_unvisited_size_3510, glam_args)
                    _unvisited_stored_3509 = glam_release!(_unvisited_stored_3509, glam_args)
                    if _unvisited_to_sparse_3511[]
                        _unvisited_to_sparse_3511 = glam_release!(_unvisited_to_sparse_3511, glam_args)
                        _unvisited_alt_3477 = glam_release!(_unvisited_alt_3477, glam_args)
                        _unvisited_alt_3477 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_use_dense_3495, G, frontier, level, level_idx, unvisited, ) = kernel_42c8521da6dc4542a258aac236fa6b59(unvisited, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_use_dense_3495, G, frontier, level, level_idx, _unvisited_alt_3477, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_3511 = glam_release!(_unvisited_to_sparse_3511, glam_args)
                    end
                else
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_use_dense_3495, G, frontier, level, level_idx, unvisited, ) = kernel_b268cf7e2b3f43a68d12ee7de319eabb(_unvisited_alt_3477, frontier, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_use_dense_3495, G, level, level_idx, unvisited, finch_size(_unvisited_alt_3477, 0))
                end
            end
            _unvisited_in_dense_3479 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, _unvisited_use_dense_3495, G, frontier, level, level_idx, unvisited, ) = kernel_072a8fbdb942416f9eb4737f40d6f38c(_unvisited_use_dense_3495, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_3479)
            _frontier_stored_3457 = glam_dimension_size(frontier, 0)
            if _unvisited_use_dense_3495[]
                _unvisited_use_dense_3495 = glam_release!(_unvisited_use_dense_3495, glam_args)
                _unvisited_stored_3460 = glam_nnz(unvisited, _unvisited_nnz_count_3480, 0)
                _push_pull_cost_3463 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_3464 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_3465 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _push_pull_condition_3465, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_359c60c08c2f46f9bd94c16763647907(_frontier_stored_3457, _G_stored_3458, _G_stored_3459, _unvisited_stored_3460, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _push_pull_cost_3463, _push_pull_cost_3464, _push_pull_condition_3465)
                _frontier_stored_3457 = glam_release!(_frontier_stored_3457, glam_args)
                _push_pull_cost_3463 = glam_release!(_push_pull_cost_3463, glam_args)
                _push_pull_cost_3464 = glam_release!(_push_pull_cost_3464, glam_args)
                _unvisited_stored_3460 = glam_release!(_unvisited_stored_3460, glam_args)
                if _push_pull_condition_3465[]
                    _push_pull_condition_3465 = glam_release!(_push_pull_condition_3465, glam_args)
                    ___frontier_3453_alt_3513_size_3558 = glam_size(__frontier_3453_alt_3513, 0)
                    _frontier_stored_3559 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_3562 = glam_nnz(unvisited, _unvisited_nnz_count_3480, 0)
                    __frontier_3453_est_3563 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_3453_use_dense_3557 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3557, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_a5357f96aa7040ec8834e242ada51b3c(_frontier_stored_3559, _G_stored_3560, _G_stored_3561, _unvisited_stored_3562, ___frontier_3453_alt_3513_size_3558, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_est_3563, __frontier_3453_use_dense_3557)
                    ___frontier_3453_alt_3513_size_3558 = glam_release!(___frontier_3453_alt_3513_size_3558, glam_args)
                    __frontier_3453_est_3563 = glam_release!(__frontier_3453_est_3563, glam_args)
                    _frontier_stored_3559 = glam_release!(_frontier_stored_3559, glam_args)
                    _unvisited_stored_3562 = glam_release!(_unvisited_stored_3562, glam_args)
                    if __frontier_3453_use_dense_3557[]
                        ___frontier_3453_alt_3513_nnz_count_3516 = glam_release!(___frontier_3453_alt_3513_nnz_count_3516, glam_args)
                        __frontier_3453_alt_3513 = glam_release!(__frontier_3453_alt_3513, glam_args)
                        __frontier_3453_alt_3513 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_3453_alt_3513_nnz_count_3516 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        ____frontier_3453_alt_3513_nnz_count_3516_local_8078 = Finch.Scalar{0, Int64}(0)
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ___frontier_3453_alt_3513_nnz_count_3516, ) = kernel_6f28bb4d98034ba49b417efd70aa6017(frontier, G, unvisited, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, level, level_idx, __frontier_3453_alt_3513, ___frontier_3453_alt_3513_nnz_count_3516, ____frontier_3453_alt_3513_nnz_count_3516_local_8078, finch_size(frontier, 0), finch_size(G, 1))
                        ____frontier_3453_alt_3513_nnz_count_3516_local_8078 = glam_release!(____frontier_3453_alt_3513_nnz_count_3516_local_8078, glam_args)
                        __frontier_3453_use_dense_3557 = glam_release!(__frontier_3453_use_dense_3557, glam_args)
                        ___frontier_3453_alt_3513_stored_3564 = glam_nnz(__frontier_3453_alt_3513, ___frontier_3453_alt_3513_nnz_count_3516, 0)
                        ___frontier_3453_alt_3513_size_3565 = glam_size(__frontier_3453_alt_3513, 0)
                        __frontier_3453_use_dense_3557 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_3453_to_sparse_3566 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_to_sparse_3566, __frontier_3453_use_dense_3557, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_7ff391cdc5734da68c5e39a4bbebea31(___frontier_3453_alt_3513_stored_3564, ___frontier_3453_alt_3513_size_3565, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_use_dense_3557, __frontier_3453_to_sparse_3566)
                        ___frontier_3453_alt_3513_size_3565 = glam_release!(___frontier_3453_alt_3513_size_3565, glam_args)
                        ___frontier_3453_alt_3513_stored_3564 = glam_release!(___frontier_3453_alt_3513_stored_3564, glam_args)
                        if __frontier_3453_to_sparse_3566[]
                            __frontier_3453_to_sparse_3566 = glam_release!(__frontier_3453_to_sparse_3566, glam_args)
                            _frontier_3453 = glam_release!(_frontier_3453, glam_args)
                            _frontier_3453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_3453_alt_3513, 0), ))
                            (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3557, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_c35651e97f3548099fa31b8accc8cc0d(__frontier_3453_alt_3513, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_use_dense_3557, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _frontier_3453, finch_size(__frontier_3453_alt_3513, 0))
                        else
                            __frontier_3453_to_sparse_3566 = glam_release!(__frontier_3453_to_sparse_3566, glam_args)
                        end
                    else
                        _frontier_3453 = glam_release!(_frontier_3453, glam_args)
                        _frontier_3453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3557, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_4d7112552515423c94b3bc65e8c1c754(frontier, G, unvisited, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3557, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, level, level_idx, _frontier_3453, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    __frontier_3453_in_dense_3515 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_9399c4fd5e6841fdbcae3b6dfaef95b1(__frontier_3453_use_dense_3557, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_in_dense_3515)
                    __frontier_3453_use_dense_3557 = glam_release!(__frontier_3453_use_dense_3557, glam_args)
                else
                    _push_pull_condition_3465 = glam_release!(_push_pull_condition_3465, glam_args)
                    ___frontier_3453_alt_3513_size_3568 = glam_size(__frontier_3453_alt_3513, 0)
                    _unvisited_stored_3570 = glam_nnz(unvisited, _unvisited_nnz_count_3480, 0)
                    _frontier_stored_3571 = glam_dimension_size(frontier, 0)
                    __frontier_3453_est_3573 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_3453_use_dense_3567 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3567, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_26ce315546334054997454f46d626978(__G_T_3456_stored_3569, _unvisited_stored_3570, _frontier_stored_3571, __G_T_3456_stored_3572, ___frontier_3453_alt_3513_size_3568, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_est_3573, __frontier_3453_use_dense_3567)
                    ___frontier_3453_alt_3513_size_3568 = glam_release!(___frontier_3453_alt_3513_size_3568, glam_args)
                    __frontier_3453_est_3573 = glam_release!(__frontier_3453_est_3573, glam_args)
                    _frontier_stored_3571 = glam_release!(_frontier_stored_3571, glam_args)
                    _unvisited_stored_3570 = glam_release!(_unvisited_stored_3570, glam_args)
                    if __frontier_3453_use_dense_3567[]
                        ___frontier_3453_alt_3513_nnz_count_3516 = glam_release!(___frontier_3453_alt_3513_nnz_count_3516, glam_args)
                        __frontier_3453_alt_3513 = glam_release!(__frontier_3453_alt_3513, glam_args)
                        __frontier_3453_alt_3513 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_3456, 0), ))
                        ___frontier_3453_alt_3513_nnz_count_3516 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_8475 = Finch.ShortCircuitScalar{false, Bool}()
                        ____frontier_3453_alt_3513_nnz_count_3516_local_8555 = Finch.Scalar{0, Int64}(0)
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ___frontier_3453_alt_3513_nnz_count_3516, ) = kernel_66801fc5767d49fc9e756833bf7fe881(frontier, _G_T_3456, unvisited, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, level, level_idx, __frontier_3453_alt_3513, ___frontier_3453_alt_3513_nnz_count_3516, _short_circuit_8475, ____frontier_3453_alt_3513_nnz_count_3516_local_8555, finch_size(frontier, 0), finch_size(_G_T_3456, 0))
                        ____frontier_3453_alt_3513_nnz_count_3516_local_8555 = glam_release!(____frontier_3453_alt_3513_nnz_count_3516_local_8555, glam_args)
                        __frontier_3453_use_dense_3567 = glam_release!(__frontier_3453_use_dense_3567, glam_args)
                        _short_circuit_8475 = glam_release!(_short_circuit_8475, glam_args)
                        ___frontier_3453_alt_3513_stored_3574 = glam_nnz(__frontier_3453_alt_3513, ___frontier_3453_alt_3513_nnz_count_3516, 0)
                        ___frontier_3453_alt_3513_size_3575 = glam_size(__frontier_3453_alt_3513, 0)
                        __frontier_3453_use_dense_3567 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_3453_to_sparse_3576 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_to_sparse_3576, __frontier_3453_use_dense_3567, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_7ff391cdc5734da68c5e39a4bbebea31(___frontier_3453_alt_3513_stored_3574, ___frontier_3453_alt_3513_size_3575, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_use_dense_3567, __frontier_3453_to_sparse_3576)
                        ___frontier_3453_alt_3513_size_3575 = glam_release!(___frontier_3453_alt_3513_size_3575, glam_args)
                        ___frontier_3453_alt_3513_stored_3574 = glam_release!(___frontier_3453_alt_3513_stored_3574, glam_args)
                        if __frontier_3453_to_sparse_3576[]
                            __frontier_3453_to_sparse_3576 = glam_release!(__frontier_3453_to_sparse_3576, glam_args)
                            _frontier_3453 = glam_release!(_frontier_3453, glam_args)
                            _frontier_3453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_3453_alt_3513, 0), ))
                            (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3567, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_c35651e97f3548099fa31b8accc8cc0d(__frontier_3453_alt_3513, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_use_dense_3567, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _frontier_3453, finch_size(__frontier_3453_alt_3513, 0))
                        else
                            __frontier_3453_to_sparse_3576 = glam_release!(__frontier_3453_to_sparse_3576, glam_args)
                        end
                    else
                        _frontier_3453 = glam_release!(_frontier_3453, glam_args)
                        _frontier_3453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_3456, 0), ))
                        _short_circuit_8558 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3567, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_ee62f0375a21429c9bc70c0cc0806b12(frontier, _G_T_3456, unvisited, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3567, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, level, level_idx, _frontier_3453, _short_circuit_8558, finch_size(frontier, 0), finch_size(_G_T_3456, 0))
                        _short_circuit_8558 = glam_release!(_short_circuit_8558, glam_args)
                    end
                    __frontier_3453_in_dense_3515 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_9399c4fd5e6841fdbcae3b6dfaef95b1(__frontier_3453_use_dense_3567, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_in_dense_3515)
                    __frontier_3453_use_dense_3567 = glam_release!(__frontier_3453_use_dense_3567, glam_args)
                end
            else
                _unvisited_use_dense_3495 = glam_release!(_unvisited_use_dense_3495, glam_args)
                _unvisited_stored_3460 = glam_dimension_size(_unvisited_alt_3477, 0)
                _push_pull_cost_3463 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_3464 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_3465 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _push_pull_condition_3465, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_359c60c08c2f46f9bd94c16763647907(_frontier_stored_3457, _G_stored_3458, _G_stored_3459, _unvisited_stored_3460, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _push_pull_cost_3463, _push_pull_cost_3464, _push_pull_condition_3465)
                _frontier_stored_3457 = glam_release!(_frontier_stored_3457, glam_args)
                _push_pull_cost_3463 = glam_release!(_push_pull_cost_3463, glam_args)
                _push_pull_cost_3464 = glam_release!(_push_pull_cost_3464, glam_args)
                _unvisited_stored_3460 = glam_release!(_unvisited_stored_3460, glam_args)
                if _push_pull_condition_3465[]
                    _push_pull_condition_3465 = glam_release!(_push_pull_condition_3465, glam_args)
                    ___frontier_3453_alt_3513_size_3578 = glam_size(__frontier_3453_alt_3513, 0)
                    _frontier_stored_3579 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_3477_stored_3582 = glam_dimension_size(_unvisited_alt_3477, 0)
                    __frontier_3453_est_3583 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_3453_use_dense_3577 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3577, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_433dbd005a1848859fe6a3091422c5bc(_frontier_stored_3579, _G_stored_3580, _G_stored_3581, __unvisited_alt_3477_stored_3582, ___frontier_3453_alt_3513_size_3578, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_est_3583, __frontier_3453_use_dense_3577)
                    ___frontier_3453_alt_3513_size_3578 = glam_release!(___frontier_3453_alt_3513_size_3578, glam_args)
                    __frontier_3453_est_3583 = glam_release!(__frontier_3453_est_3583, glam_args)
                    __unvisited_alt_3477_stored_3582 = glam_release!(__unvisited_alt_3477_stored_3582, glam_args)
                    _frontier_stored_3579 = glam_release!(_frontier_stored_3579, glam_args)
                    if __frontier_3453_use_dense_3577[]
                        ___frontier_3453_alt_3513_nnz_count_3516 = glam_release!(___frontier_3453_alt_3513_nnz_count_3516, glam_args)
                        __frontier_3453_alt_3513 = glam_release!(__frontier_3453_alt_3513, glam_args)
                        __frontier_3453_alt_3513 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_3453_alt_3513_nnz_count_3516 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        ____frontier_3453_alt_3513_nnz_count_3516_local_9116 = Finch.Scalar{0, Int64}(0)
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ___frontier_3453_alt_3513_nnz_count_3516, ) = kernel_787d4514518242a9a9044e9263158693(frontier, G, _unvisited_alt_3477, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_in_dense_3479, level, level_idx, unvisited, __frontier_3453_alt_3513, ___frontier_3453_alt_3513_nnz_count_3516, ____frontier_3453_alt_3513_nnz_count_3516_local_9116, finch_size(frontier, 0), finch_size(G, 1))
                        ____frontier_3453_alt_3513_nnz_count_3516_local_9116 = glam_release!(____frontier_3453_alt_3513_nnz_count_3516_local_9116, glam_args)
                        __frontier_3453_use_dense_3577 = glam_release!(__frontier_3453_use_dense_3577, glam_args)
                        ___frontier_3453_alt_3513_stored_3584 = glam_nnz(__frontier_3453_alt_3513, ___frontier_3453_alt_3513_nnz_count_3516, 0)
                        ___frontier_3453_alt_3513_size_3585 = glam_size(__frontier_3453_alt_3513, 0)
                        __frontier_3453_use_dense_3577 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_3453_to_sparse_3586 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_to_sparse_3586, __frontier_3453_use_dense_3577, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_7ff391cdc5734da68c5e39a4bbebea31(___frontier_3453_alt_3513_stored_3584, ___frontier_3453_alt_3513_size_3585, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_use_dense_3577, __frontier_3453_to_sparse_3586)
                        ___frontier_3453_alt_3513_size_3585 = glam_release!(___frontier_3453_alt_3513_size_3585, glam_args)
                        ___frontier_3453_alt_3513_stored_3584 = glam_release!(___frontier_3453_alt_3513_stored_3584, glam_args)
                        if __frontier_3453_to_sparse_3586[]
                            __frontier_3453_to_sparse_3586 = glam_release!(__frontier_3453_to_sparse_3586, glam_args)
                            _frontier_3453 = glam_release!(_frontier_3453, glam_args)
                            _frontier_3453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_3453_alt_3513, 0), ))
                            (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3577, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_c35651e97f3548099fa31b8accc8cc0d(__frontier_3453_alt_3513, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_use_dense_3577, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _frontier_3453, finch_size(__frontier_3453_alt_3513, 0))
                        else
                            __frontier_3453_to_sparse_3586 = glam_release!(__frontier_3453_to_sparse_3586, glam_args)
                        end
                    else
                        _frontier_3453 = glam_release!(_frontier_3453, glam_args)
                        _frontier_3453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3577, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_9e27090cb472420f98c67b4397246022(frontier, G, _unvisited_alt_3477, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3577, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_alt_3466, _unvisited_in_dense_3479, level, level_idx, unvisited, _frontier_3453, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    __frontier_3453_in_dense_3515 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_9399c4fd5e6841fdbcae3b6dfaef95b1(__frontier_3453_use_dense_3577, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_in_dense_3515)
                    __frontier_3453_use_dense_3577 = glam_release!(__frontier_3453_use_dense_3577, glam_args)
                else
                    _push_pull_condition_3465 = glam_release!(_push_pull_condition_3465, glam_args)
                    ___frontier_3453_alt_3513_size_3588 = glam_size(__frontier_3453_alt_3513, 0)
                    __unvisited_alt_3477_stored_3590 = glam_dimension_size(_unvisited_alt_3477, 0)
                    _frontier_stored_3591 = glam_dimension_size(frontier, 0)
                    __frontier_3453_est_3593 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_3453_use_dense_3587 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3587, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_e6b602c630394dc3b28ada087e8b23a4(__G_T_3456_stored_3589, __unvisited_alt_3477_stored_3590, _frontier_stored_3591, __G_T_3456_stored_3592, ___frontier_3453_alt_3513_size_3588, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_est_3593, __frontier_3453_use_dense_3587)
                    ___frontier_3453_alt_3513_size_3588 = glam_release!(___frontier_3453_alt_3513_size_3588, glam_args)
                    __frontier_3453_est_3593 = glam_release!(__frontier_3453_est_3593, glam_args)
                    __unvisited_alt_3477_stored_3590 = glam_release!(__unvisited_alt_3477_stored_3590, glam_args)
                    _frontier_stored_3591 = glam_release!(_frontier_stored_3591, glam_args)
                    if __frontier_3453_use_dense_3587[]
                        ___frontier_3453_alt_3513_nnz_count_3516 = glam_release!(___frontier_3453_alt_3513_nnz_count_3516, glam_args)
                        __frontier_3453_alt_3513 = glam_release!(__frontier_3453_alt_3513, glam_args)
                        __frontier_3453_alt_3513 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_3456, 0), ))
                        ___frontier_3453_alt_3513_nnz_count_3516 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_9513 = Finch.ShortCircuitScalar{false, Bool}()
                        ____frontier_3453_alt_3513_nnz_count_3516_local_9593 = Finch.Scalar{0, Int64}(0)
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ___frontier_3453_alt_3513_nnz_count_3516, ) = kernel_d6cfcfaf4bd5490f96ef0d6fdb56a951(frontier, _G_T_3456, _unvisited_alt_3477, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_in_dense_3479, G, level, level_idx, unvisited, __frontier_3453_alt_3513, ___frontier_3453_alt_3513_nnz_count_3516, _short_circuit_9513, ____frontier_3453_alt_3513_nnz_count_3516_local_9593, finch_size(frontier, 0), finch_size(_G_T_3456, 0))
                        ____frontier_3453_alt_3513_nnz_count_3516_local_9593 = glam_release!(____frontier_3453_alt_3513_nnz_count_3516_local_9593, glam_args)
                        __frontier_3453_use_dense_3587 = glam_release!(__frontier_3453_use_dense_3587, glam_args)
                        _short_circuit_9513 = glam_release!(_short_circuit_9513, glam_args)
                        ___frontier_3453_alt_3513_stored_3594 = glam_nnz(__frontier_3453_alt_3513, ___frontier_3453_alt_3513_nnz_count_3516, 0)
                        ___frontier_3453_alt_3513_size_3595 = glam_size(__frontier_3453_alt_3513, 0)
                        __frontier_3453_use_dense_3587 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_3453_to_sparse_3596 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_to_sparse_3596, __frontier_3453_use_dense_3587, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_7ff391cdc5734da68c5e39a4bbebea31(___frontier_3453_alt_3513_stored_3594, ___frontier_3453_alt_3513_size_3595, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_use_dense_3587, __frontier_3453_to_sparse_3596)
                        ___frontier_3453_alt_3513_size_3595 = glam_release!(___frontier_3453_alt_3513_size_3595, glam_args)
                        ___frontier_3453_alt_3513_stored_3594 = glam_release!(___frontier_3453_alt_3513_stored_3594, glam_args)
                        if __frontier_3453_to_sparse_3596[]
                            __frontier_3453_to_sparse_3596 = glam_release!(__frontier_3453_to_sparse_3596, glam_args)
                            _frontier_3453 = glam_release!(_frontier_3453, glam_args)
                            _frontier_3453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_3453_alt_3513, 0), ))
                            (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3587, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_c35651e97f3548099fa31b8accc8cc0d(__frontier_3453_alt_3513, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_use_dense_3587, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _frontier_3453, finch_size(__frontier_3453_alt_3513, 0))
                        else
                            __frontier_3453_to_sparse_3596 = glam_release!(__frontier_3453_to_sparse_3596, glam_args)
                        end
                    else
                        _frontier_3453 = glam_release!(_frontier_3453, glam_args)
                        _frontier_3453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_3456, 0), ))
                        _short_circuit_9596 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3587, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_a02fd42bc36742ac85c0e64260ba82fa(frontier, _G_T_3456, _unvisited_alt_3477, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_use_dense_3587, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_alt_3466, _unvisited_in_dense_3479, G, level, level_idx, unvisited, _frontier_3453, _short_circuit_9596, finch_size(frontier, 0), finch_size(_G_T_3456, 0))
                        _short_circuit_9596 = glam_release!(_short_circuit_9596, glam_args)
                    end
                    __frontier_3453_in_dense_3515 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_9399c4fd5e6841fdbcae3b6dfaef95b1(__frontier_3453_use_dense_3587, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_3453_in_dense_3515)
                    __frontier_3453_use_dense_3587 = glam_release!(__frontier_3453_use_dense_3587, glam_args)
                end
            end
        end
        __frontier_alt_3466_size_3471 = glam_size(_frontier_alt_3466, 0)
        if __frontier_3453_in_dense_3515[]
            __frontier_3453_stored_3472 = glam_nnz(__frontier_3453_alt_3513, ___frontier_3453_alt_3513_nnz_count_3516, 0)
            _frontier_est_3473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_3470 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _frontier_use_dense_3470, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_eec7c3cd3707451e97e912c4d05f621b(__frontier_3453_stored_3472, __frontier_alt_3466_size_3471, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _frontier_est_3473, _frontier_use_dense_3470)
            __frontier_3453_stored_3472 = glam_release!(__frontier_3453_stored_3472, glam_args)
            __frontier_alt_3466_size_3471 = glam_release!(__frontier_alt_3466_size_3471, glam_args)
            _frontier_est_3473 = glam_release!(_frontier_est_3473, glam_args)
            if _frontier_use_dense_3470[]
                __frontier_alt_3466_nnz_count_3469 = glam_release!(__frontier_alt_3466_nnz_count_3469, glam_args)
                _frontier_alt_3466 = glam_release!(_frontier_alt_3466, glam_args)
                _frontier_alt_3466 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_3453_alt_3513, 0), ))
                __frontier_alt_3466_nnz_count_3469 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                ___frontier_alt_3466_nnz_count_3469_local_10150 = Finch.Scalar{0, Int64}(0)
                (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_alt_3466_nnz_count_3469, ) = kernel_f2e235df910e4228bc944256b4c39154(__frontier_3453_alt_3513, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _frontier_alt_3466, __frontier_alt_3466_nnz_count_3469, ___frontier_alt_3466_nnz_count_3469_local_10150, finch_size(__frontier_3453_alt_3513, 0))
                ___frontier_alt_3466_nnz_count_3469_local_10150 = glam_release!(___frontier_alt_3466_nnz_count_3469_local_10150, glam_args)
                _frontier_use_dense_3470 = glam_release!(_frontier_use_dense_3470, glam_args)
                __frontier_alt_3466_stored_3474 = glam_nnz(_frontier_alt_3466, __frontier_alt_3466_nnz_count_3469, 0)
                __frontier_alt_3466_size_3475 = glam_size(_frontier_alt_3466, 0)
                _frontier_use_dense_3470 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_3476 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _frontier_to_sparse_3476, _frontier_use_dense_3470, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_e039243df0514088979f179e2874feb2(__frontier_alt_3466_stored_3474, __frontier_alt_3466_size_3475, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _frontier_use_dense_3470, _frontier_to_sparse_3476)
                __frontier_alt_3466_size_3475 = glam_release!(__frontier_alt_3466_size_3475, glam_args)
                __frontier_alt_3466_stored_3474 = glam_release!(__frontier_alt_3466_stored_3474, glam_args)
                if _frontier_to_sparse_3476[]
                    _frontier_to_sparse_3476 = glam_release!(_frontier_to_sparse_3476, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_3453_alt_3513, 0), ))
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _frontier_use_dense_3470, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_1734fa81c39849e6bfc7487f581bb526(__frontier_3453_alt_3513, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _frontier_use_dense_3470, _unvisited_alt_3477, _unvisited_in_dense_3479, G, level, level_idx, unvisited, frontier, finch_size(__frontier_3453_alt_3513, 0))
                else
                    _frontier_to_sparse_3476 = glam_release!(_frontier_to_sparse_3476, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_3453_alt_3513, 0), ))
                (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _frontier_use_dense_3470, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_1734fa81c39849e6bfc7487f581bb526(__frontier_3453_alt_3513, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _frontier_use_dense_3470, _unvisited_alt_3477, _unvisited_in_dense_3479, G, level, level_idx, unvisited, frontier, finch_size(__frontier_3453_alt_3513, 0))
            end
        else
            __frontier_3453_stored_3472 = glam_dimension_size(_frontier_3453, 0)
            _frontier_est_3473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_3470 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _frontier_use_dense_3470, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_eec7c3cd3707451e97e912c4d05f621b(__frontier_3453_stored_3472, __frontier_alt_3466_size_3471, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _frontier_est_3473, _frontier_use_dense_3470)
            __frontier_3453_stored_3472 = glam_release!(__frontier_3453_stored_3472, glam_args)
            __frontier_alt_3466_size_3471 = glam_release!(__frontier_alt_3466_size_3471, glam_args)
            _frontier_est_3473 = glam_release!(_frontier_est_3473, glam_args)
            if _frontier_use_dense_3470[]
                __frontier_alt_3466_nnz_count_3469 = glam_release!(__frontier_alt_3466_nnz_count_3469, glam_args)
                _frontier_alt_3466 = glam_release!(_frontier_alt_3466, glam_args)
                _frontier_alt_3466 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_3453, 0), ))
                __frontier_alt_3466_nnz_count_3469 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                ___frontier_alt_3466_nnz_count_3469_local_10553 = Finch.Scalar{0, Int64}(0)
                (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, __frontier_alt_3466_nnz_count_3469, ) = kernel_090e5a13125844ff8964a34f42cf48a7(_frontier_3453, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _frontier_alt_3466, __frontier_alt_3466_nnz_count_3469, ___frontier_alt_3466_nnz_count_3469_local_10553, finch_size(_frontier_3453, 0))
                ___frontier_alt_3466_nnz_count_3469_local_10553 = glam_release!(___frontier_alt_3466_nnz_count_3469_local_10553, glam_args)
                _frontier_use_dense_3470 = glam_release!(_frontier_use_dense_3470, glam_args)
                __frontier_alt_3466_stored_3474 = glam_nnz(_frontier_alt_3466, __frontier_alt_3466_nnz_count_3469, 0)
                __frontier_alt_3466_size_3475 = glam_size(_frontier_alt_3466, 0)
                _frontier_use_dense_3470 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_3476 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _frontier_to_sparse_3476, _frontier_use_dense_3470, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_e039243df0514088979f179e2874feb2(__frontier_alt_3466_stored_3474, __frontier_alt_3466_size_3475, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, _frontier_use_dense_3470, _frontier_to_sparse_3476)
                __frontier_alt_3466_size_3475 = glam_release!(__frontier_alt_3466_size_3475, glam_args)
                __frontier_alt_3466_stored_3474 = glam_release!(__frontier_alt_3466_stored_3474, glam_args)
                if _frontier_to_sparse_3476[]
                    _frontier_to_sparse_3476 = glam_release!(_frontier_to_sparse_3476, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_3466, 0), ))
                    (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _frontier_use_dense_3470, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_29c692a7e658465c878fcc3f031162c1(_frontier_alt_3466, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_use_dense_3470, _unvisited_alt_3477, _unvisited_in_dense_3479, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_3466, 0))
                else
                    _frontier_to_sparse_3476 = glam_release!(_frontier_to_sparse_3476, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_3453, 0), ))
                (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _frontier_use_dense_3470, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_9d6206a31d254c9dae2dd8e78c2cd5a5(_frontier_3453, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_alt_3466, _frontier_use_dense_3470, _unvisited_alt_3477, _unvisited_in_dense_3479, G, level, level_idx, unvisited, frontier, finch_size(_frontier_3453, 0))
            end
        end
        _frontier_in_dense_3468 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _frontier_in_dense_3468, _frontier_use_dense_3470, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, ) = kernel_e2f5d94f04d0464799c7dcaa88cac94f(_frontier_use_dense_3470, level_idx, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, unvisited, _frontier_in_dense_3468)
        if _frontier_use_dense_3470[]
            _frontier_use_dense_3470 = glam_release!(_frontier_use_dense_3470, glam_args)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _nonempty_local_10875 = Finch.Scalar{false, Bool}(false)
            (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _frontier_in_dense_3468, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_b20d5b011d754652accc17e5614b979f(_frontier_alt_3466, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_in_dense_3468, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, unvisited, nonempty, _nonempty_local_10875, finch_size(_frontier_alt_3466, 0))
            _nonempty_local_10875 = glam_release!(_nonempty_local_10875, glam_args)
        else
            _frontier_use_dense_3470 = glam_release!(_frontier_use_dense_3470, glam_args)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _nonempty_local_10958 = Finch.Scalar{false, Bool}(false)
            (__G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _frontier_in_dense_3468, _unvisited_alt_3477, _unvisited_in_dense_3479, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_81fc47b3a1dd4849bb8688785d47a7c8(frontier, __G_T_3456_stored_3461, __G_T_3456_stored_3462, __G_T_3456_stored_3529, __G_T_3456_stored_3532, __G_T_3456_stored_3549, __G_T_3456_stored_3552, __G_T_3456_stored_3569, __G_T_3456_stored_3572, __G_T_3456_stored_3589, __G_T_3456_stored_3592, __frontier_3453_alt_3513, __frontier_3453_in_dense_3515, _G_T_3456, _G_stored_3458, _G_stored_3459, _G_stored_3520, _G_stored_3521, _G_stored_3540, _G_stored_3541, _G_stored_3560, _G_stored_3561, _G_stored_3580, _G_stored_3581, _frontier_3453, _frontier_alt_3466, _frontier_in_dense_3468, _unvisited_alt_3477, _unvisited_in_dense_3479, G, level, level_idx, unvisited, nonempty, _nonempty_local_10958, finch_size(frontier, 0))
            _nonempty_local_10958 = glam_release!(_nonempty_local_10958, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_3453_alt_3513_nnz_count_3516 = glam_release!(___frontier_3453_alt_3513_nnz_count_3516, glam_args)
    __G_T_3456_stored_3461 = glam_release!(__G_T_3456_stored_3461, glam_args)
    __G_T_3456_stored_3462 = glam_release!(__G_T_3456_stored_3462, glam_args)
    __G_T_3456_stored_3529 = glam_release!(__G_T_3456_stored_3529, glam_args)
    __G_T_3456_stored_3532 = glam_release!(__G_T_3456_stored_3532, glam_args)
    __G_T_3456_stored_3549 = glam_release!(__G_T_3456_stored_3549, glam_args)
    __G_T_3456_stored_3552 = glam_release!(__G_T_3456_stored_3552, glam_args)
    __G_T_3456_stored_3569 = glam_release!(__G_T_3456_stored_3569, glam_args)
    __G_T_3456_stored_3572 = glam_release!(__G_T_3456_stored_3572, glam_args)
    __G_T_3456_stored_3589 = glam_release!(__G_T_3456_stored_3589, glam_args)
    __G_T_3456_stored_3592 = glam_release!(__G_T_3456_stored_3592, glam_args)
    __frontier_3453_alt_3513 = glam_release!(__frontier_3453_alt_3513, glam_args)
    __frontier_alt_3466_nnz_count_3469 = glam_release!(__frontier_alt_3466_nnz_count_3469, glam_args)
    _G_T_3456 = glam_release!(_G_T_3456, glam_args)
    _G_stored_3458 = glam_release!(_G_stored_3458, glam_args)
    _G_stored_3459 = glam_release!(_G_stored_3459, glam_args)
    _G_stored_3520 = glam_release!(_G_stored_3520, glam_args)
    _G_stored_3521 = glam_release!(_G_stored_3521, glam_args)
    _G_stored_3540 = glam_release!(_G_stored_3540, glam_args)
    _G_stored_3541 = glam_release!(_G_stored_3541, glam_args)
    _G_stored_3560 = glam_release!(_G_stored_3560, glam_args)
    _G_stored_3561 = glam_release!(_G_stored_3561, glam_args)
    _G_stored_3580 = glam_release!(_G_stored_3580, glam_args)
    _G_stored_3581 = glam_release!(_G_stored_3581, glam_args)
    _frontier_3453 = glam_release!(_frontier_3453, glam_args)
    _frontier_alt_3466 = glam_release!(_frontier_alt_3466, glam_args)
    _unvisited_alt_3477 = glam_release!(_unvisited_alt_3477, glam_args)
    _unvisited_nnz_count_3480 = glam_release!(_unvisited_nnz_count_3480, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_3468[]
        _frontier_in_dense_3468 = glam_release!(_frontier_in_dense_3468, glam_args)
    else
        _frontier_in_dense_3468 = glam_release!(_frontier_in_dense_3468, glam_args)
    end
    _unvisited_in_alt_3512 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_3453_in_dense_3515, _unvisited_in_alt_3512, level, ) = kernel_212e9775b99c4aeb8e7c2afee01cf715(_unvisited_in_dense_3479, __frontier_3453_in_dense_3515, level, _unvisited_in_alt_3512)
    _unvisited_in_dense_3479 = glam_release!(_unvisited_in_dense_3479, glam_args)
    if _unvisited_in_alt_3512[]
        _unvisited_in_alt_3512 = glam_release!(_unvisited_in_alt_3512, glam_args)
    else
        _unvisited_in_alt_3512 = glam_release!(_unvisited_in_alt_3512, glam_args)
    end
    if __frontier_3453_in_dense_3515[]
        __frontier_3453_in_dense_3515 = glam_release!(__frontier_3453_in_dense_3515, glam_args)
    else
        __frontier_3453_in_dense_3515 = glam_release!(__frontier_3453_in_dense_3515, glam_args)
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
