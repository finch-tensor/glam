module Glam_bfs

using Finch

const GLAM_ARG_NAMES = ("G", "source", )

first_arg(x, y...) = x
# Python modes count from the last Julia axis, starting at 0.
finch_size(t, mode) = size(t)[length(size(t)) - mode]

# The value of the 0-d tensor t, which a kernel takes as a Finch.Scalar.
function glam_scalar_value(t)
    val = t.lvl.val
    return isempty(val) ? Finch.fill_value(t) : val[1]
end

# Store the value of the Finch.Scalar s, which a kernel ran on, in the 0-d
# tensor t it stands for.
function glam_scalar_store!(t, s)
    val = t.lvl.val
    isempty(val) ? push!(val, s.val) : (val[1] = s.val)
    return t
end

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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#2886 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: G, frontier, level, level_idx, nonempty, unvisited, #unvisited_nnz_count#2886
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{0, Int64}(0)
        v9 = 1
    Finch.@finch_kernel function kernel_f1f61fc1347545a291e067e5dec8f813_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v9)
        if !isequal(true,false)
            v0[identity(v1[] + 1)] <<Finch.initwrite(false)>>= true
        end
        v7 .= 0
        for v13 = 1:v9
            v2[v13] := true
            v7[] += !isequal(true,false)
        end
        v5[] := 1
        v6[] := true
        return v3,v0,v4,v5,v6,v2,v7
    end
end)

function kernel_f1f61fc1347545a291e067e5dec8f813(v0, v1, v2, v3, v4, v5, v6, v7, v9)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_f1f61fc1347545a291e067e5dec8f813_scalars(v0, glam_s_v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v9)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2874 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, #G_T#2861, #G_stored#2864, #frontier#2856, #frontier_alt#2872, #frontier_in_dense#2874, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_079cabface7643c69a907929dccd5849_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := false
        return v0,v1,v2,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_079cabface7643c69a907929dccd5849(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_079cabface7643c69a907929dccd5849_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 2
# arguments: ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2874 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, #G_T#2861, #G_stored#2864, #frontier#2856, #frontier_alt#2872, #frontier_in_dense#2874, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4eac47e347e64a0999bdbdf5fc23f338_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := true
        return v0,v1,v2,v3,v4,v5,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_4eac47e347e64a0999bdbdf5fc23f338(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_4eac47e347e64a0999bdbdf5fc23f338_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 3
# arguments: ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2874 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #frontier#2856, #frontier_alt#2872, #frontier_in_dense#2874, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ac0a31d406c8419c8ef383afe9693537_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := false
        return v0,v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_ac0a31d406c8419c8ef383afe9693537(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_ac0a31d406c8419c8ef383afe9693537_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 4
# arguments: #unvisited_stored#2890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2872_size#3004 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#2888 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#2891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2887 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_use_dense#2887, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Scalar{0.0, Float64}(0.0)
        v24 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f2b87670ad064168b3064dbbb3be8dc0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min(min(v0[],max(v1[],1)),v2[])
        v24[] := (v23[] > (0.04 * v2[]))
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v24,v18,v19,v20,v21,v22
    end
end)

function kernel_f2b87670ad064168b3064dbbb3be8dc0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v23))
    glam_s_v24 = Finch.Scalar{false, Bool}(glam_scalar_value(v24))
    glam_results = kernel_f2b87670ad064168b3064dbbb3be8dc0_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v24, glam_s_v24)
    return map(x -> x === glam_s_v24 ? v24 : x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 5
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#2886 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#3261 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2886
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
    Finch.@finch_kernel function kernel_9e07240afb2f4e44ace58d6700ad80e3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= 0
        for v33 = 1:v22
            let v34 = v1[v33]
                v0[v33] |= (v34 * v2[])
                v21[] += Finch.and(v3[v33],v34)
            end
        end
        v20[] += -(v21[])
        for v35 = 1:v22
            v3[v35] &= !(v1[v35])
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v1,v17,v18,v19,v0,v2,v3,v20
    end
end)

function kernel_9e07240afb2f4e44ace58d6700ad80e3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_9e07240afb2f4e44ace58d6700ad80e3_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, glam_s_v21, v22)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 6
# arguments: #unvisited_stored#2892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2893 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2887 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2894 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_to_sparse#2894, #unvisited_use_dense#2887, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Scalar{false, Bool}(false)
        v23 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_27d3a90e2f704dcb9e8da70a37369f61_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := (v0[] > (0.04 * v1[]))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v23,v22,v17,v18,v19,v20,v21
    end
end)

function kernel_27d3a90e2f704dcb9e8da70a37369f61(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_results = kernel_27d3a90e2f704dcb9e8da70a37369f61_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 7
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2887 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_use_dense#2887, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_eac4916fddab40e2bf18e928cd505457_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

function kernel_eac4916fddab40e2bf18e928cd505457(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_eac4916fddab40e2bf18e928cd505457_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 8
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2887 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_use_dense#2887, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_b4c6ca92e6054225b6173372f20e2bdf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v32 = 1:v21
            let v33 = v3[v32]
                let v34 = v1[v32]
                    v0[v32] |= (v34 * v2[])
                    if !isequal(Finch.and(v33,!(v34)),false)
                        v20[v32] <<Finch.initwrite(false)>>= Finch.and(v33,!(v34))
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v1,v20,v17,v18,v19,v0,v2,v3
    end
end)

function kernel_b4c6ca92e6054225b6173372f20e2bdf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_b4c6ca92e6054225b6173372f20e2bdf_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 9
# arguments: ##unvisited_alt#2883_stored#2897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2872_size#3004 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#2895 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#2898 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2887 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_use_dense#2887, G, frontier, level, level_idx, unvisited
# reuses kernel_f2b87670ad064168b3064dbbb3be8dc0

# block kernel 10
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#2886 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2886
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
    Finch.@finch_kernel function kernel_434563fb076c4346b787a8b2768b797c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= false
        v20 .= 0
        for v32 = 1:v21
            let v33 = v3[v32]
                let v34 = v1[v32]
                    v0[v32] |= (v34 * v2[])
                    v19[v32] <<Finch.initwrite(false)>>= Finch.and(v33,!(v34))
                    v20[] += !isequal(Finch.and(v33,!(v34)),false)
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v1,v3,v17,v18,v0,v2,v19,v20
    end
end)

function kernel_434563fb076c4346b787a8b2768b797c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_434563fb076c4346b787a8b2768b797c_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 11
# arguments: #unvisited_stored#2899 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2900 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2887 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2901 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_to_sparse#2901, #unvisited_use_dense#2887, G, frontier, level, level_idx, unvisited
# reuses kernel_27d3a90e2f704dcb9e8da70a37369f61

# block kernel 12
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2887 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_use_dense#2887, G, frontier, level, level_idx, unvisited
# reuses kernel_eac4916fddab40e2bf18e928cd505457

# block kernel 13
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2887 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_use_dense#2887, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_6348c19e96e2416f9484a3e614fb3585_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v32 = 1:v21
            let v33 = v1[v32]
                v0[v32] |= (v33 * v2[])
                v3[v32] &= !(v33)
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v1,v3,v17,v18,v19,v0,v2,v20
    end
end)

function kernel_6348c19e96e2416f9484a3e614fb3585(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_6348c19e96e2416f9484a3e614fb3585_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 14
# arguments: #unvisited_use_dense#2887 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, #unvisited_use_dense#2887, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6f5a7b7995c24fa9946395ae965ae8e8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v0,v16,v17,v18,v19,v20
    end
end)

function kernel_6f5a7b7995c24fa9946395ae965ae8e8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_6f5a7b7995c24fa9946395ae965ae8e8_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v19 ? v19 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 15
# arguments: #frontier_stored#2862 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2863 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2865 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_size#2866 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2868 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2869 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2871 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #push_pull_condition#2871, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Scalar{false, Bool}(false)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Scalar{0.0, Float64}(0.0)
        v27 = Finch.Scalar{0.0, Float64}(0.0)
        v28 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_038627ddfc854aaaa1e98b9c12dbb1ce_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v26[] := (max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1))
        v27[] := (max(min(v4[],v3[]),1) * max(min(min(v0[],v5[]),(v6[] / max(max(v0[],v5[]),1))),1))
        v28[] := (v26[] <= v27[])
        return v5,v7,v8,v9,v10,v11,v12,v2,v13,v14,v15,v16,v17,v18,v28,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_038627ddfc854aaaa1e98b9c12dbb1ce(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_s_v24 = Finch.Scalar{0, Int64}(glam_scalar_value(v24))
    glam_s_v26 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v26))
    glam_s_v27 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v27))
    glam_s_v28 = Finch.Scalar{false, Bool}(glam_scalar_value(v28))
    glam_results = kernel_038627ddfc854aaaa1e98b9c12dbb1ce_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, glam_s_v24, v25, glam_s_v26, glam_s_v27, glam_s_v28)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v24, glam_s_v24)
    glam_scalar_store!(v26, glam_s_v26)
    glam_scalar_store!(v27, glam_s_v27)
    glam_scalar_store!(v28, glam_s_v28)
    return map(x -> x === glam_s_v28 ? v28 : x === glam_s_v27 ? v27 : x === glam_s_v26 ? v26 : x === glam_s_v24 ? v24 : x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 16
# arguments: ##frontier_alt#2872_size#2924 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#2925 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2856_alt#2918_size#2923 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_est#2928 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_use_dense#2922 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2922, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Scalar{0.0, Float64}(0.0)
        v26 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_818fe356fe4c4b1eb4bbbf81f815b035_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v26,v11,v12,v2,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

function kernel_818fe356fe4c4b1eb4bbbf81f815b035(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v25 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v25))
    glam_s_v26 = Finch.Scalar{false, Bool}(glam_scalar_value(v26))
    glam_results = kernel_818fe356fe4c4b1eb4bbbf81f815b035_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v25 ? v25 : x === glam_s_v23 ? v23 : x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 17
# arguments: #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2856_alt#2918_nnz_count#2921 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited, ###frontier#2856_alt#2918_nnz_count#2921
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_8c4143e5d0914776992b4725c7542a3b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v33 = 1:v22
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v24
                        v20[v35] |= Finch.and(Finch.and(v34,v1[v35,v33]),v2[v35])
                    end
                end
            end
        end
        v21 .= 0
        for v36 = 1:v24
            v21[] += !isequal(v20[v36],false)
        end
        return v3,v4,v5,v6,v7,v20,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v1,v17,v18,v19,v2,v21
    end
end)

function kernel_8c4143e5d0914776992b4725c7542a3b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_8c4143e5d0914776992b4725c7542a3b_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 18
# arguments: ###frontier#2856_alt#2918_stored#2929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2856_alt#2918_size#2930 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_use_dense#2922 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2856_to_sparse#2931 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_to_sparse#2931, ##frontier#2856_use_dense#2922, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Scalar{false, Bool}(false)
        v24 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_8ca46845b8ec4d0293387de775c9e7b0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := (v0[] > (0.04 * v1[]))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !(v23[])
        return v2,v3,v4,v5,v6,v7,v24,v23,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

function kernel_8ca46845b8ec4d0293387de775c9e7b0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_s_v24 = Finch.Scalar{false, Bool}(glam_scalar_value(v24))
    glam_results = kernel_8ca46845b8ec4d0293387de775c9e7b0_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v24, glam_s_v24)
    return map(x -> x === glam_s_v24 ? v24 : x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v17 ? v17 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 19
# arguments: ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_use_dense#2922 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2922, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
    Finch.@finch_kernel function kernel_508e0c3ebdea41b0b37a7ef673b4f113_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

function kernel_508e0c3ebdea41b0b37a7ef673b4f113(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_508e0c3ebdea41b0b37a7ef673b4f113_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 20
# arguments: #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_use_dense#2922 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2922, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_fe20daf53db745139c6967e9eda8b7b0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_fe20daf53db745139c6967e9eda8b7b0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_fe20daf53db745139c6967e9eda8b7b0_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 21
# arguments: ##frontier#2856_use_dense#2922 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_16b88060a92044da9f2f605b9acb7f2b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v22,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_16b88060a92044da9f2f605b9acb7f2b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_results = kernel_16b88060a92044da9f2f605b9acb7f2b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 22
# arguments: ##G_T#2861_size#2934 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#2935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2872_size#2936 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2856_alt#2918_size#2933 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_est#2938 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_use_dense#2932 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2932, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Scalar{0.0, Float64}(0.0)
        v26 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_af86c90143b44fd097809071fdfe2aa3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(min(v2[],v3[]),(v2[] / max(max(v2[],v3[]),1))),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v3,v6,v7,v8,v9,v26,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

function kernel_af86c90143b44fd097809071fdfe2aa3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v25 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v25))
    glam_s_v26 = Finch.Scalar{false, Bool}(glam_scalar_value(v26))
    glam_results = kernel_af86c90143b44fd097809071fdfe2aa3_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v25 ? v25 : x === glam_s_v23 ? v23 : x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 23
# arguments: #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2856_alt#2918_nnz_count#2921 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#4260 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited, ###frontier#2856_alt#2918_nnz_count#2921
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_a5c743a8f50e480a9cece01c982aefad_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        v21 .= 0
        for v34 = 1:v24
            let v35 = v2[v34]
                if !isequal(v35,false)
                    v22 .= false
                    for v36 = 1:v23
                        v22[] |= Finch.and(Finch.and(v0[v36],v1[v36,v34]),v35)
                    end
                    v20[v34] |= v22[]
                    v21[] += !isequal(v22[],false)
                end
            end
        end
        return v3,v4,v5,v6,v7,v20,v1,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v18,v19,v2,v21
    end
end)

function kernel_a5c743a8f50e480a9cece01c982aefad(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_a5c743a8f50e480a9cece01c982aefad_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 24
# arguments: ###frontier#2856_alt#2918_stored#2939 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2856_alt#2918_size#2940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_use_dense#2932 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2856_to_sparse#2941 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_to_sparse#2941, ##frontier#2856_use_dense#2932, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_8ca46845b8ec4d0293387de775c9e7b0

# block kernel 25
# arguments: ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_use_dense#2932 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2932, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_508e0c3ebdea41b0b37a7ef673b4f113

# block kernel 26
# arguments: #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_use_dense#2932 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#4320 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2932, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_91389b8a23e44e1090b9caf1c3b6d39e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_91389b8a23e44e1090b9caf1c3b6d39e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_91389b8a23e44e1090b9caf1c3b6d39e_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 27
# arguments: ##frontier#2856_use_dense#2932 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_16b88060a92044da9f2f605b9acb7f2b

# block kernel 28
# arguments: #frontier_stored#2862 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2863 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2865 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_size#2866 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2868 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2869 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2871 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #push_pull_condition#2871, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_038627ddfc854aaaa1e98b9c12dbb1ce

# block kernel 29
# arguments: ##frontier_alt#2872_size#2944 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#2945 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#2883_stored#2947 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2856_alt#2918_size#2943 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_est#2948 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_use_dense#2942 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2942, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Scalar{0.0, Float64}(0.0)
        v26 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_fe9129da08fb44c282a4e16c79b6e98b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v26,v11,v12,v13,v2,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

function kernel_fe9129da08fb44c282a4e16c79b6e98b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v25 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v25))
    glam_s_v26 = Finch.Scalar{false, Bool}(glam_scalar_value(v26))
    glam_results = kernel_fe9129da08fb44c282a4e16c79b6e98b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v25 ? v25 : x === glam_s_v23 ? v23 : x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 30
# arguments: #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2856_alt#2918_nnz_count#2921 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited, ###frontier#2856_alt#2918_nnz_count#2921
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_bd86b3f686a04d3dac72a8d8a4dbbad6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v33 = 1:v22
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v24
                        v20[v35] |= Finch.and(Finch.and(v34,v1[v35,v33]),v2[Finch.follow(v35)])
                    end
                end
            end
        end
        v21 .= 0
        for v36 = 1:v24
            v21[] += !isequal(v20[v36],false)
        end
        return v3,v4,v5,v6,v7,v20,v8,v9,v10,v11,v12,v13,v14,v0,v2,v15,v1,v16,v17,v18,v19,v21
    end
end)

function kernel_bd86b3f686a04d3dac72a8d8a4dbbad6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_bd86b3f686a04d3dac72a8d8a4dbbad6_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 31
# arguments: ###frontier#2856_alt#2918_stored#2949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2856_alt#2918_size#2950 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_use_dense#2942 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2856_to_sparse#2951 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_to_sparse#2951, ##frontier#2856_use_dense#2942, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_8ca46845b8ec4d0293387de775c9e7b0

# block kernel 32
# arguments: ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_use_dense#2942 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2942, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_508e0c3ebdea41b0b37a7ef673b4f113

# block kernel 33
# arguments: #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_use_dense#2942 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2942, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_357d0e743b9f4506b8dc289d026ec16d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_357d0e743b9f4506b8dc289d026ec16d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_357d0e743b9f4506b8dc289d026ec16d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, v20, v21, v22, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 34
# arguments: ##frontier#2856_use_dense#2942 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_16b88060a92044da9f2f605b9acb7f2b

# block kernel 35
# arguments: ##G_T#2861_size#2954 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#2883_stored#2955 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2872_size#2956 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2856_alt#2918_size#2953 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_est#2958 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_use_dense#2952 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2952, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Scalar{0.0, Float64}(0.0)
        v26 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6cbe6f24af7c4101993a944f0a7c8e15_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(min(v2[],v3[]),(v2[] / max(max(v2[],v3[]),1))),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v3,v7,v8,v9,v26,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

function kernel_6cbe6f24af7c4101993a944f0a7c8e15(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v25 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v25))
    glam_s_v26 = Finch.Scalar{false, Bool}(glam_scalar_value(v26))
    glam_results = kernel_6cbe6f24af7c4101993a944f0a7c8e15_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v25 ? v25 : x === glam_s_v23 ? v23 : x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 36
# arguments: #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2856_alt#2918_nnz_count#2921 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#5042 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited, ###frontier#2856_alt#2918_nnz_count#2921
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_d73313ece75c46debcc6d488b3fb43f8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        v21 .= 0
        for v34 = 1:v24
            let v35 = v2[v34]
                if !isequal(v35,false)
                    v22 .= false
                    for v36 = 1:v23
                        v22[] |= Finch.and(Finch.and(v0[v36],v1[v36,v34]),v35)
                    end
                    v20[v34] |= v22[]
                    v21[] += !isequal(v22[],false)
                end
            end
        end
        return v3,v4,v5,v6,v7,v20,v1,v8,v9,v10,v11,v12,v13,v0,v2,v14,v15,v16,v17,v18,v19,v21
    end
end)

function kernel_d73313ece75c46debcc6d488b3fb43f8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_d73313ece75c46debcc6d488b3fb43f8_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v23, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 37
# arguments: ###frontier#2856_alt#2918_stored#2959 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2856_alt#2918_size#2960 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_use_dense#2952 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2856_to_sparse#2961 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_to_sparse#2961, ##frontier#2856_use_dense#2952, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_8ca46845b8ec4d0293387de775c9e7b0

# block kernel 38
# arguments: ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_use_dense#2952 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2952, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_508e0c3ebdea41b0b37a7ef673b4f113

# block kernel 39
# arguments: #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_use_dense#2952 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#5102 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2952, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_0207d7c8946648e09450914a8872a217_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_0207d7c8946648e09450914a8872a217(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_0207d7c8946648e09450914a8872a217_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, v23, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 40
# arguments: ##frontier#2856_use_dense#2952 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_16b88060a92044da9f2f605b9acb7f2b

# block kernel 41
# arguments: #frontier_size#3005 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#3006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_size#2903 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##semiring_operand#2859_size#2904 :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##semiring_operand#2859_size#2904, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_size#2903, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Scalar{0.0, Float64}(0.0)
    Finch.@finch_kernel function kernel_3098e64e6fc849c494996e1bb6efd0d3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v23[] := (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v23,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

function kernel_3098e64e6fc849c494996e1bb6efd0d3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v23))
    glam_results = kernel_3098e64e6fc849c494996e1bb6efd0d3_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v17 ? v17 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 42
# arguments: #unvisited_stored#2905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##semiring_operand#2859_size#2904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2903 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#2906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2902 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_use_dense#2902, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Scalar{0.0, Float64}(0.0)
        v24 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a85080b4d70c44db890b5a30acedbef2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min(min(v0[],max(v1[],1)),v2[])
        v24[] := (v23[] > (0.04 * v2[]))
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v24,v18,v19,v20,v21,v22
    end
end)

function kernel_a85080b4d70c44db890b5a30acedbef2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v23))
    glam_s_v24 = Finch.Scalar{false, Bool}(glam_scalar_value(v24))
    glam_results = kernel_a85080b4d70c44db890b5a30acedbef2_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v24, glam_s_v24)
    return map(x -> x === glam_s_v24 ? v24 : x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 43
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#2886 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#5511 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2886
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
    Finch.@finch_kernel function kernel_8e899a717f444c0d8894f44b18a007fd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= 0
        for v33 = 1:v22
            let v34 = v1[v33]
                v0[v33] |= (v34 * v2[])
                v21[] += Finch.and(v3[v33],v34)
            end
        end
        v20[] += -(v21[])
        for v35 = 1:v22
            v3[v35] &= !(v1[v35])
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v1,v0,v2,v3,v20
    end
end)

function kernel_8e899a717f444c0d8894f44b18a007fd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_8e899a717f444c0d8894f44b18a007fd_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, glam_s_v21, v22)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 44
# arguments: #unvisited_stored#2907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2908 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2902 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2909 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_to_sparse#2909, #unvisited_use_dense#2902, G, frontier, level, level_idx, unvisited
# reuses kernel_27d3a90e2f704dcb9e8da70a37369f61

# block kernel 45
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2902 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_use_dense#2902, G, frontier, level, level_idx, unvisited
# reuses kernel_eac4916fddab40e2bf18e928cd505457

# block kernel 46
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2902 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_use_dense#2902, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_fc1bbe89e51140a6a6ee254d89087a09_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v32 = 1:v21
            let v33 = v3[v32]
                let v34 = v1[v32]
                    v0[v32] |= (v34 * v2[])
                    if !isequal(Finch.and(v33,!(v34)),false)
                        v20[v32] <<Finch.initwrite(false)>>= Finch.and(v33,!(v34))
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20,v18,v19,v1,v0,v2,v3
    end
end)

function kernel_fc1bbe89e51140a6a6ee254d89087a09(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_fc1bbe89e51140a6a6ee254d89087a09_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, v21)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 47
# arguments: #frontier_size#3005 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#3006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_size#2910 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##semiring_operand#2859_size#2911 :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##semiring_operand#2859_size#2911, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_size#2910, G, frontier, level, level_idx, unvisited
# reuses kernel_3098e64e6fc849c494996e1bb6efd0d3

# block kernel 48
# arguments: ##unvisited_alt#2883_stored#2912 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##semiring_operand#2859_size#2911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2910 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#2913 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2902 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_use_dense#2902, G, frontier, level, level_idx, unvisited
# reuses kernel_a85080b4d70c44db890b5a30acedbef2

# block kernel 49
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#2886 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2886
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
    Finch.@finch_kernel function kernel_0be35ec5b6f94eda985dd2963c26ed89_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= false
        v20 .= 0
        for v32 = 1:v21
            let v33 = v3[v32]
                let v34 = v1[v32]
                    v0[v32] |= (v34 * v2[])
                    v19[v32] <<Finch.initwrite(false)>>= Finch.and(v33,!(v34))
                    v20[] += !isequal(Finch.and(v33,!(v34)),false)
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v3,v18,v1,v0,v2,v19,v20
    end
end)

function kernel_0be35ec5b6f94eda985dd2963c26ed89(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_0be35ec5b6f94eda985dd2963c26ed89_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 50
# arguments: #unvisited_stored#2914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2915 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2902 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2916 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_to_sparse#2916, #unvisited_use_dense#2902, G, frontier, level, level_idx, unvisited
# reuses kernel_27d3a90e2f704dcb9e8da70a37369f61

# block kernel 51
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2902 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_use_dense#2902, G, frontier, level, level_idx, unvisited
# reuses kernel_eac4916fddab40e2bf18e928cd505457

# block kernel 52
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2902 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_use_dense#2902, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_34c533c539104d3aa23656fa8155fbf6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v32 = 1:v21
            let v33 = v1[v32]
                v0[v32] |= (v33 * v2[])
                v3[v32] &= !(v33)
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v3,v18,v19,v1,v0,v2,v20
    end
end)

function kernel_34c533c539104d3aa23656fa8155fbf6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_34c533c539104d3aa23656fa8155fbf6_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, v21)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 53
# arguments: #unvisited_use_dense#2902 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, #unvisited_use_dense#2902, G, frontier, level, level_idx, unvisited
# reuses kernel_6f5a7b7995c24fa9946395ae965ae8e8

# block kernel 54
# arguments: #frontier_stored#2862 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2863 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2865 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_size#2866 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2868 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2869 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2871 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #push_pull_condition#2871, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_038627ddfc854aaaa1e98b9c12dbb1ce

# block kernel 55
# arguments: #frontier_stored#2964 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2965 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2856_alt#2918_size#2963 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_est#2968 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_use_dense#2962 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2962, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Scalar{0.0, Float64}(0.0)
        v26 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_e3c2081993974d8baf286c41dedf41dc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v26,v11,v12,v13,v14,v2,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

function kernel_e3c2081993974d8baf286c41dedf41dc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v25 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v25))
    glam_s_v26 = Finch.Scalar{false, Bool}(glam_scalar_value(v26))
    glam_results = kernel_e3c2081993974d8baf286c41dedf41dc_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v25 ? v25 : x === glam_s_v23 ? v23 : x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 56
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2856_alt#2918_nnz_count#2921 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited, ###frontier#2856_alt#2918_nnz_count#2921
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_6734cbf1e7f2453b93860cc3735561af_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v33 = 1:v22
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v24
                        v20[v35] |= Finch.and(Finch.and(v34,v1[v35,v33]),v2[v35])
                    end
                end
            end
        end
        v21 .= 0
        for v36 = 1:v24
            v21[] += !isequal(v20[v36],false)
        end
        return v3,v4,v5,v6,v7,v20,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v1,v0,v18,v19,v2,v21
    end
end)

function kernel_6734cbf1e7f2453b93860cc3735561af(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_6734cbf1e7f2453b93860cc3735561af_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, glam_s_v19, v20, glam_s_v21, v22, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v19 ? v19 : x === glam_s_v17 ? v17 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 57
# arguments: ###frontier#2856_alt#2918_stored#2969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2856_alt#2918_size#2970 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_use_dense#2962 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2856_to_sparse#2971 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_to_sparse#2971, ##frontier#2856_use_dense#2962, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_8ca46845b8ec4d0293387de775c9e7b0

# block kernel 58
# arguments: ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_use_dense#2962 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2962, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_508e0c3ebdea41b0b37a7ef673b4f113

# block kernel 59
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_use_dense#2962 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2962, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_901ee8a6dd5d40a0bc51ba3e29b06250_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_901ee8a6dd5d40a0bc51ba3e29b06250(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_901ee8a6dd5d40a0bc51ba3e29b06250_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, glam_s_v20, v21, v22, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 60
# arguments: ##frontier#2856_use_dense#2962 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_16b88060a92044da9f2f605b9acb7f2b

# block kernel 61
# arguments: ##G_T#2861_size#2974 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#2975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#2976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2978 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#2856_alt#2918_size#2973 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_est#2979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_use_dense#2972 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2972, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Scalar{false, Bool}(false)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Scalar{0.0, Float64}(0.0)
        v27 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_eb5c8ebc895942c58149511d9005f3ab_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min((max(min(v0[],v1[]),1) * max(min(min(v2[],v3[]),(v4[] / max(max(v2[],v3[]),1))),1)),v5[])
        v27[] := (v26[] > (0.04 * v5[]))
        return v6,v7,v8,v3,v9,v10,v27,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_eb5c8ebc895942c58149511d9005f3ab(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_s_v24 = Finch.Scalar{0, Int64}(glam_scalar_value(v24))
    glam_s_v26 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v26))
    glam_s_v27 = Finch.Scalar{false, Bool}(glam_scalar_value(v27))
    glam_results = kernel_eb5c8ebc895942c58149511d9005f3ab_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, glam_s_v24, v25, glam_s_v26, glam_s_v27)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v24, glam_s_v24)
    glam_scalar_store!(v26, glam_s_v26)
    glam_scalar_store!(v27, glam_s_v27)
    return map(x -> x === glam_s_v27 ? v27 : x === glam_s_v26 ? v26 : x === glam_s_v24 ? v24 : x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 62
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2856_alt#2918_nnz_count#2921 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#6571 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited, ###frontier#2856_alt#2918_nnz_count#2921
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_afd626222a814da5a958cc86044a27ea_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        v21 .= 0
        for v34 = 1:v24
            let v35 = v2[v34]
                if !isequal(v35,false)
                    v22 .= false
                    for v36 = 1:v23
                        v22[] |= Finch.and(Finch.and(v0[Finch.follow(v36)],v1[v36,v34]),v35)
                    end
                    v20[v34] |= v22[]
                    v21[] += !isequal(v22[],false)
                end
            end
        end
        return v3,v4,v5,v6,v7,v20,v1,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v0,v18,v19,v2,v21
    end
end)

function kernel_afd626222a814da5a958cc86044a27ea(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_afd626222a814da5a958cc86044a27ea_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 63
# arguments: ###frontier#2856_alt#2918_stored#2980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2856_alt#2918_size#2981 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_use_dense#2972 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2856_to_sparse#2982 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_to_sparse#2982, ##frontier#2856_use_dense#2972, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_8ca46845b8ec4d0293387de775c9e7b0

# block kernel 64
# arguments: ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_use_dense#2972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2972, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_508e0c3ebdea41b0b37a7ef673b4f113

# block kernel 65
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_use_dense#2972 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#6631 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2972, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_6f1615e2005b4cb891615f51ef15cce2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_6f1615e2005b4cb891615f51ef15cce2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_6f1615e2005b4cb891615f51ef15cce2_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 66
# arguments: ##frontier#2856_use_dense#2972 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_16b88060a92044da9f2f605b9acb7f2b

# block kernel 67
# arguments: #frontier_stored#2862 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2863 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2865 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_size#2866 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2868 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2869 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2871 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #push_pull_condition#2871, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_038627ddfc854aaaa1e98b9c12dbb1ce

# block kernel 68
# arguments: #frontier_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2986 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#2883_stored#2988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2856_alt#2918_size#2984 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_est#2989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_use_dense#2983 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2983, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v25 = Finch.Scalar{0.0, Float64}(0.0)
        v26 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b3e38c5c8af3442a93c536619464d456_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v26,v11,v12,v13,v14,v15,v2,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

function kernel_b3e38c5c8af3442a93c536619464d456(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v25 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v25))
    glam_s_v26 = Finch.Scalar{false, Bool}(glam_scalar_value(v26))
    glam_results = kernel_b3e38c5c8af3442a93c536619464d456_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v25 ? v25 : x === glam_s_v23 ? v23 : x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 69
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2856_alt#2918_nnz_count#2921 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited, ###frontier#2856_alt#2918_nnz_count#2921
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_04cc8e6c926f496e9b88f41c3ac02126_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v33 = 1:v22
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v24
                        v20[v35] |= Finch.and(Finch.and(v34,v1[v35,v33]),v2[Finch.follow(v35)])
                    end
                end
            end
        end
        v21 .= 0
        for v36 = 1:v24
            v21[] += !isequal(v20[v36],false)
        end
        return v3,v4,v5,v6,v7,v20,v8,v9,v10,v11,v12,v13,v14,v15,v2,v16,v1,v0,v17,v18,v19,v21
    end
end)

function kernel_04cc8e6c926f496e9b88f41c3ac02126(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_04cc8e6c926f496e9b88f41c3ac02126_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 70
# arguments: ###frontier#2856_alt#2918_stored#2990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2856_alt#2918_size#2991 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_use_dense#2983 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2856_to_sparse#2992 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_to_sparse#2992, ##frontier#2856_use_dense#2983, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_8ca46845b8ec4d0293387de775c9e7b0

# block kernel 71
# arguments: ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_use_dense#2983 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2983, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_508e0c3ebdea41b0b37a7ef673b4f113

# block kernel 72
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_use_dense#2983 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2983, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_dda3c49d16b14302a053140b46bd1077_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_dda3c49d16b14302a053140b46bd1077(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_dda3c49d16b14302a053140b46bd1077_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, glam_s_v19, v20, v21, v22, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 73
# arguments: ##frontier#2856_use_dense#2983 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_16b88060a92044da9f2f605b9acb7f2b

# block kernel 74
# arguments: ##G_T#2861_size#2995 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#2883_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#2997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2999 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#2856_alt#2918_size#2994 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_est#3000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_use_dense#2993 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2993, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Scalar{false, Bool}(false)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v26 = Finch.Scalar{0.0, Float64}(0.0)
        v27 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a850f4038c4a42fcb1edf3645299cab9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min((max(min(v0[],v1[]),1) * max(min(min(v2[],v3[]),(v4[] / max(max(v2[],v3[]),1))),1)),v5[])
        v27[] := (v26[] > (0.04 * v5[]))
        return v6,v7,v8,v9,v3,v10,v27,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_a850f4038c4a42fcb1edf3645299cab9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_s_v24 = Finch.Scalar{0, Int64}(glam_scalar_value(v24))
    glam_s_v26 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v26))
    glam_s_v27 = Finch.Scalar{false, Bool}(glam_scalar_value(v27))
    glam_results = kernel_a850f4038c4a42fcb1edf3645299cab9_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, glam_s_v24, v25, glam_s_v26, glam_s_v27)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v24, glam_s_v24)
    glam_scalar_store!(v26, glam_s_v26)
    glam_scalar_store!(v27, glam_s_v27)
    return map(x -> x === glam_s_v27 ? v27 : x === glam_s_v26 ? v26 : x === glam_s_v24 ? v24 : x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 75
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2856_alt#2918_nnz_count#2921 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#7355 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited, ###frontier#2856_alt#2918_nnz_count#2921
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_50e436f48d9a4f8db1702e24ec14cbe7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        v21 .= 0
        for v34 = 1:v24
            let v35 = v2[v34]
                if !isequal(v35,false)
                    v22 .= false
                    for v36 = 1:v23
                        v22[] |= Finch.and(Finch.and(v0[Finch.follow(v36)],v1[v36,v34]),v35)
                    end
                    v20[v34] |= v22[]
                    v21[] += !isequal(v22[],false)
                end
            end
        end
        return v3,v4,v5,v6,v7,v20,v1,v8,v9,v10,v11,v12,v13,v14,v2,v15,v16,v0,v17,v18,v19,v21
    end
end)

function kernel_50e436f48d9a4f8db1702e24ec14cbe7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_50e436f48d9a4f8db1702e24ec14cbe7_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v23, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 76
# arguments: ###frontier#2856_alt#2918_stored#3001 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2856_alt#2918_size#3002 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_use_dense#2993 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2856_to_sparse#3003 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_to_sparse#3003, ##frontier#2856_use_dense#2993, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_8ca46845b8ec4d0293387de775c9e7b0

# block kernel 77
# arguments: ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_use_dense#2993 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2993, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_508e0c3ebdea41b0b37a7ef673b4f113

# block kernel 78
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_use_dense#2993 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#7415 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_use_dense#2993, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_e229ee410c4242c18c5b3cb18d63b420_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_e229ee410c4242c18c5b3cb18d63b420(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_e229ee410c4242c18c5b3cb18d63b420_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, v21, v22, v23, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 79
# arguments: ##frontier#2856_use_dense#2993 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_16b88060a92044da9f2f605b9acb7f2b

# block kernel 80
# arguments: ##frontier#2856_stored#2878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2872_size#2877 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#2879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#2876 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #frontier_use_dense#2876, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v24 = Finch.Scalar{0.0, Float64}(0.0)
        v25 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_fe7b01fc4bda4346aec3993b709d9290_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := min(max(v0[],1),v1[])
        v25[] := (v24[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v25,v17,v18,v19,v20,v21,v22,v23
    end
end)

function kernel_fe7b01fc4bda4346aec3993b709d9290(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v24 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v24))
    glam_s_v25 = Finch.Scalar{false, Bool}(glam_scalar_value(v25))
    glam_results = kernel_fe7b01fc4bda4346aec3993b709d9290_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24, glam_s_v25)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v24, glam_s_v24)
    glam_scalar_store!(v25, glam_s_v25)
    return map(x -> x === glam_s_v25 ? v25 : x === glam_s_v24 ? v24 : x === glam_s_v22 ? v22 : x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 81
# arguments: ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#2872_nnz_count#2875 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited, ##frontier_alt#2872_nnz_count#2875
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
    Finch.@finch_kernel function kernel_11a642b4c94844fdb7293e5186078370_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        v22 .= 0
        for v34 = 1:v23
            let v35 = v0[v34]
                v21[v34] <<Finch.initwrite(false)>>= v35
                v22[] += !isequal(v35,false)
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13,v21,v14,v15,v16,v17,v18,v19,v20,v22
    end
end)

function kernel_11a642b4c94844fdb7293e5186078370(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_11a642b4c94844fdb7293e5186078370_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, glam_s_v22, v23)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 82
# arguments: ##frontier_alt#2872_stored#2880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2872_size#2881 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2876 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#2882 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #frontier_to_sparse#2882, #frontier_use_dense#2876, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v24 = Finch.Scalar{false, Bool}(false)
        v25 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c1163971ea9249a89c12306b988669f8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := (v0[] > (0.04 * v1[]))
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= !(v24[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v25,v24,v17,v18,v19,v20,v21,v22,v23
    end
end)

function kernel_c1163971ea9249a89c12306b988669f8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v24 = Finch.Scalar{false, Bool}(glam_scalar_value(v24))
    glam_s_v25 = Finch.Scalar{false, Bool}(glam_scalar_value(v25))
    glam_results = kernel_c1163971ea9249a89c12306b988669f8_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24, glam_s_v25)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v24, glam_s_v24)
    glam_scalar_store!(v25, glam_s_v25)
    return map(x -> x === glam_s_v25 ? v25 : x === glam_s_v24 ? v24 : x === glam_s_v22 ? v22 : x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 83
# arguments: ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2876 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #frontier_use_dense#2876, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = 1
    Finch.@finch_kernel function kernel_009ad3e433744431b1cc8b5414f6abe7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

function kernel_009ad3e433744431b1cc8b5414f6abe7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_009ad3e433744431b1cc8b5414f6abe7_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 84
# arguments: ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2876 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #frontier_use_dense#2876, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_009ad3e433744431b1cc8b5414f6abe7

# block kernel 85
# arguments: ##frontier#2856_stored#2878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2872_size#2877 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#2879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#2876 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #frontier_use_dense#2876, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_fe7b01fc4bda4346aec3993b709d9290

# block kernel 86
# arguments: #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#2872_nnz_count#2875 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited, ##frontier_alt#2872_nnz_count#2875
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
    Finch.@finch_kernel function kernel_16270488135241ba95576079e64289a3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        v22 .= 0
        for v34 = 1:v23
            let v35 = v0[v34]
                v21[v34] <<Finch.initwrite(false)>>= v35
                v22[] += !isequal(v35,false)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v21,v14,v15,v16,v17,v18,v19,v20,v22
    end
end)

function kernel_16270488135241ba95576079e64289a3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_16270488135241ba95576079e64289a3_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, glam_s_v22, v23)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 87
# arguments: ##frontier_alt#2872_stored#2880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2872_size#2881 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2876 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#2882 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #frontier_to_sparse#2882, #frontier_use_dense#2876, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
# reuses kernel_c1163971ea9249a89c12306b988669f8

# block kernel 88
# arguments: #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2876 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #frontier_use_dense#2876, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = 1
    Finch.@finch_kernel function kernel_c84993d7358f4d0d9631bc6a6b37fc51_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

function kernel_c84993d7358f4d0d9631bc6a6b37fc51(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_c84993d7358f4d0d9631bc6a6b37fc51_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 89
# arguments: #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2876 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #frontier_use_dense#2876, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = 1
    Finch.@finch_kernel function kernel_91d95fc42ebb4061a19d7811e0d8c3b1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

function kernel_91d95fc42ebb4061a19d7811e0d8c3b1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_91d95fc42ebb4061a19d7811e0d8c3b1_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 90
# arguments: #frontier_use_dense#2876 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2874 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #frontier_in_dense#2874, #frontier_use_dense#2876, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_aa61e1c413ee4ada8c3d6637cdfc85e7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v23,v0,v17,v18,v19,v20,v21,v1,v22
    end
end)

function kernel_aa61e1c413ee4ada8c3d6637cdfc85e7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_results = kernel_aa61e1c413ee4ada8c3d6637cdfc85e7_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, v21, v22, glam_s_v23)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 91
# arguments: ##frontier_alt#2872_stored#3007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2874 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #frontier_in_dense#2874, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v24 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c80aa2146aef492086d095cb565cac86_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= (v0[] > 0.0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24,v23
    end
end)

function kernel_c80aa2146aef492086d095cb565cac86(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v24 = Finch.Scalar{false, Bool}(glam_scalar_value(v24))
    glam_results = kernel_c80aa2146aef492086d095cb565cac86_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v24, glam_s_v24)
    return map(x -> x === glam_s_v24 ? v24 : x === glam_s_v22 ? v22 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 92
# arguments: #frontier_stored#3008 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2861_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2856_alt#2918 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2856 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2872 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2874 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2861_stored#2867, ##G_T#2861_stored#2937, ##G_T#2861_stored#2957, ##G_T#2861_stored#2977, ##G_T#2861_stored#2998, ##frontier#2856_alt#2918, ##frontier#2856_in_dense#2920, #G_T#2861, #G_stored#2864, #G_stored#2926, #G_stored#2946, #G_stored#2966, #G_stored#2987, #frontier#2856, #frontier_alt#2872, #frontier_in_dense#2874, #unvisited_alt#2883, #unvisited_in_dense#2885, G, frontier, level, level_idx, nonempty, unvisited
# reuses kernel_c80aa2146aef492086d095cb565cac86

# block kernel 93
# arguments: #unvisited_in_dense#2885 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2856_in_dense#2920 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_alt#2917 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#2856_in_dense#2920, #unvisited_in_alt#2917, level
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_23b4b295fd394a618c460f36c2d98273_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_23b4b295fd394a618c460f36c2d98273(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_23b4b295fd394a618c460f36c2d98273_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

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
    local nG0, frontier, level, unvisited, _unvisited_nnz_count_2886, level_idx, nonempty, _init_arg_2857, _frontier_2856, _G_T_2861, _G_stored_2864, __G_T_2861_stored_2867, _init_arg_2873, _frontier_alt_2872, __frontier_alt_2872_nnz_count_2875, _frontier_in_dense_2874, _init_arg_2884, _unvisited_alt_2883, _unvisited_in_dense_2885, _init_arg_2919, __frontier_2856_alt_2918, ___frontier_2856_alt_2918_nnz_count_2921, __frontier_2856_in_dense_2920, _G_stored_2926, __G_T_2861_stored_2937, _G_stored_2946, __G_T_2861_stored_2957, _G_stored_2966, __G_T_2861_stored_2977, _G_stored_2987, __G_T_2861_stored_2998, __frontier_alt_2872_size_3004, _unvisited_size_2888, _unvisited_stored_2890, _unvisited_est_2891, _unvisited_use_dense_2887, _unvisited_nnz_delta_3261, _unvisited_stored_2892, _unvisited_size_2893, _unvisited_to_sparse_2894, _unvisited_size_2895, __unvisited_alt_2883_stored_2897, _unvisited_est_2898, _unvisited_stored_2899, _unvisited_size_2900, _unvisited_to_sparse_2901, _frontier_stored_2862, _G_size_2863, _unvisited_stored_2865, __G_T_2861_size_2866, _frontier_size_2868, _push_pull_cost_2869, _push_pull_cost_2870, _push_pull_condition_2871, ___frontier_2856_alt_2918_size_2923, __frontier_alt_2872_size_2924, _G_size_2925, _unvisited_stored_2927, __frontier_2856_est_2928, __frontier_2856_use_dense_2922, ___frontier_2856_alt_2918_stored_2929, ___frontier_2856_alt_2918_size_2930, __frontier_2856_to_sparse_2931, ___frontier_2856_alt_2918_size_2933, __G_T_2861_size_2934, _unvisited_stored_2935, __frontier_alt_2872_size_2936, __frontier_2856_est_2938, __frontier_2856_use_dense_2932, _short_circuit_4260, ___frontier_2856_alt_2918_stored_2939, ___frontier_2856_alt_2918_size_2940, __frontier_2856_to_sparse_2941, _short_circuit_4320, ___frontier_2856_alt_2918_size_2943, __frontier_alt_2872_size_2944, _G_size_2945, __unvisited_alt_2883_stored_2947, __frontier_2856_est_2948, __frontier_2856_use_dense_2942, ___frontier_2856_alt_2918_stored_2949, ___frontier_2856_alt_2918_size_2950, __frontier_2856_to_sparse_2951, ___frontier_2856_alt_2918_size_2953, __G_T_2861_size_2954, __unvisited_alt_2883_stored_2955, __frontier_alt_2872_size_2956, __frontier_2856_est_2958, __frontier_2856_use_dense_2952, _short_circuit_5042, ___frontier_2856_alt_2918_stored_2959, ___frontier_2856_alt_2918_size_2960, __frontier_2856_to_sparse_2961, _short_circuit_5102, _frontier_size_3005, _frontier_stored_3006, _unvisited_size_2903, __semiring_operand_2859_size_2904, _unvisited_stored_2905, _unvisited_est_2906, _unvisited_use_dense_2902, _unvisited_nnz_delta_5511, _unvisited_stored_2907, _unvisited_size_2908, _unvisited_to_sparse_2909, _unvisited_size_2910, __semiring_operand_2859_size_2911, __unvisited_alt_2883_stored_2912, _unvisited_est_2913, _unvisited_stored_2914, _unvisited_size_2915, _unvisited_to_sparse_2916, ___frontier_2856_alt_2918_size_2963, _frontier_stored_2964, _G_size_2965, _unvisited_stored_2967, __frontier_2856_est_2968, __frontier_2856_use_dense_2962, ___frontier_2856_alt_2918_stored_2969, ___frontier_2856_alt_2918_size_2970, __frontier_2856_to_sparse_2971, ___frontier_2856_alt_2918_size_2973, __G_T_2861_size_2974, _unvisited_stored_2975, _frontier_stored_2976, _frontier_size_2978, __frontier_2856_est_2979, __frontier_2856_use_dense_2972, _short_circuit_6571, ___frontier_2856_alt_2918_stored_2980, ___frontier_2856_alt_2918_size_2981, __frontier_2856_to_sparse_2982, _short_circuit_6631, ___frontier_2856_alt_2918_size_2984, _frontier_stored_2985, _G_size_2986, __unvisited_alt_2883_stored_2988, __frontier_2856_est_2989, __frontier_2856_use_dense_2983, ___frontier_2856_alt_2918_stored_2990, ___frontier_2856_alt_2918_size_2991, __frontier_2856_to_sparse_2992, ___frontier_2856_alt_2918_size_2994, __G_T_2861_size_2995, __unvisited_alt_2883_stored_2996, _frontier_stored_2997, _frontier_size_2999, __frontier_2856_est_3000, __frontier_2856_use_dense_2993, _short_circuit_7355, ___frontier_2856_alt_2918_stored_3001, ___frontier_2856_alt_2918_size_3002, __frontier_2856_to_sparse_3003, _short_circuit_7415, __frontier_alt_2872_size_2877, __frontier_2856_stored_2878, _frontier_est_2879, _frontier_use_dense_2876, __frontier_alt_2872_stored_2880, __frontier_alt_2872_size_2881, _frontier_to_sparse_2882, __frontier_alt_2872_stored_3007, _frontier_stored_3008, _unvisited_in_alt_2917
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(nG0[])), Finch.PlusOneVector(Int64[])))
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(nG0[]))), Int(nG0[])))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _unvisited_nnz_count_2886 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_2886 = glam_release!(_unvisited_nnz_count_2886, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _unvisited_nnz_count_2886 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_2886, ) = kernel_f1f61fc1347545a291e067e5dec8f813(frontier, source, unvisited, G, level, level_idx, nonempty, _unvisited_nnz_count_2886, finch_size(unvisited, 0))
    _init_arg_2857 = glam_size(frontier, 0)
    _frontier_2856 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2857[]))), Int(_init_arg_2857[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2857[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2857 = glam_release!(_init_arg_2857, glam_args)
    _G_T_2861 = glam_transpose(G, (1, 0,))
    _G_stored_2864 = glam_dimension_size(G, 1)
    __G_T_2861_stored_2867 = glam_dimension_size(_G_T_2861, 1)
    _init_arg_2873 = glam_size(frontier, 0)
    _frontier_alt_2872 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2873[]))), Int(_init_arg_2873[])))
    _init_arg_2873 = glam_release!(_init_arg_2873, glam_args)
    __frontier_alt_2872_nnz_count_2875 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_2874 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_2861_stored_2867, _G_T_2861, _G_stored_2864, _frontier_2856, _frontier_alt_2872, _frontier_in_dense_2874, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_079cabface7643c69a907929dccd5849(__G_T_2861_stored_2867, _G_T_2861, _G_stored_2864, _frontier_2856, _frontier_alt_2872, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_2874)
    _init_arg_2884 = glam_size(unvisited, 0)
    _unvisited_alt_2883 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2884[]))), Int(_init_arg_2884[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2884[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2884 = glam_release!(_init_arg_2884, glam_args)
    _unvisited_in_dense_2885 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_2861_stored_2867, _G_T_2861, _G_stored_2864, _frontier_2856, _frontier_alt_2872, _frontier_in_dense_2874, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_4eac47e347e64a0999bdbdf5fc23f338(__G_T_2861_stored_2867, _G_T_2861, _G_stored_2864, _frontier_2856, _frontier_alt_2872, _frontier_in_dense_2874, _unvisited_alt_2883, G, frontier, level, level_idx, nonempty, unvisited, _unvisited_in_dense_2885)
    _init_arg_2919 = glam_size(_frontier_2856, 0)
    __frontier_2856_alt_2918 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2919[]))), Int(_init_arg_2919[])))
    _init_arg_2919 = glam_release!(_init_arg_2919, glam_args)
    ___frontier_2856_alt_2918_nnz_count_2921 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_2856_in_dense_2920 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_2861_stored_2867, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _frontier_2856, _frontier_alt_2872, _frontier_in_dense_2874, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_ac0a31d406c8419c8ef383afe9693537(__G_T_2861_stored_2867, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _frontier_2856, _frontier_alt_2872, _frontier_in_dense_2874, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, nonempty, unvisited, __frontier_2856_in_dense_2920)
    _G_stored_2926 = glam_dimension_size(G, 1)
    __G_T_2861_stored_2937 = glam_dimension_size(_G_T_2861, 1)
    _G_stored_2946 = glam_dimension_size(G, 1)
    __G_T_2861_stored_2957 = glam_dimension_size(_G_T_2861, 1)
    _G_stored_2966 = glam_dimension_size(G, 1)
    __G_T_2861_stored_2977 = glam_dimension_size(_G_T_2861, 1)
    _G_stored_2987 = glam_dimension_size(G, 1)
    __G_T_2861_stored_2998 = glam_dimension_size(_G_T_2861, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_2856_in_dense_2920 = glam_release!(__frontier_2856_in_dense_2920, glam_args)
        if _frontier_in_dense_2874[]
            _frontier_in_dense_2874 = glam_release!(_frontier_in_dense_2874, glam_args)
            __frontier_alt_2872_size_3004 = glam_size(_frontier_alt_2872, 0)
            if _unvisited_in_dense_2885[]
                _unvisited_in_dense_2885 = glam_release!(_unvisited_in_dense_2885, glam_args)
                _unvisited_size_2888 = glam_size(unvisited, 0)
                _unvisited_stored_2890 = glam_nnz(unvisited, _unvisited_nnz_count_2886, 0)
                _unvisited_est_2891 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2887 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_use_dense_2887, G, frontier, level, level_idx, unvisited, ) = kernel_f2b87670ad064168b3064dbbb3be8dc0(_unvisited_stored_2890, __frontier_alt_2872_size_3004, _unvisited_size_2888, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, G, frontier, level, level_idx, unvisited, _unvisited_est_2891, _unvisited_use_dense_2887)
                __frontier_alt_2872_size_3004 = glam_release!(__frontier_alt_2872_size_3004, glam_args)
                _unvisited_est_2891 = glam_release!(_unvisited_est_2891, glam_args)
                _unvisited_size_2888 = glam_release!(_unvisited_size_2888, glam_args)
                _unvisited_stored_2890 = glam_release!(_unvisited_stored_2890, glam_args)
                if _unvisited_use_dense_2887[]
                    _unvisited_nnz_delta_3261 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2886, ) = kernel_9e07240afb2f4e44ace58d6700ad80e3(level, _frontier_alt_2872, level_idx, unvisited, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _unvisited_alt_2883, G, frontier, _unvisited_nnz_count_2886, _unvisited_nnz_delta_3261, finch_size(level, 0))
                    _unvisited_nnz_delta_3261 = glam_release!(_unvisited_nnz_delta_3261, glam_args)
                    _unvisited_use_dense_2887 = glam_release!(_unvisited_use_dense_2887, glam_args)
                    _unvisited_stored_2892 = glam_nnz(unvisited, _unvisited_nnz_count_2886, 0)
                    _unvisited_size_2893 = glam_size(unvisited, 0)
                    _unvisited_use_dense_2887 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2894 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_to_sparse_2894, _unvisited_use_dense_2887, G, frontier, level, level_idx, unvisited, ) = kernel_27d3a90e2f704dcb9e8da70a37369f61(_unvisited_stored_2892, _unvisited_size_2893, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_2887, _unvisited_to_sparse_2894)
                    _unvisited_size_2893 = glam_release!(_unvisited_size_2893, glam_args)
                    _unvisited_stored_2892 = glam_release!(_unvisited_stored_2892, glam_args)
                    if _unvisited_to_sparse_2894[]
                        _unvisited_to_sparse_2894 = glam_release!(_unvisited_to_sparse_2894, glam_args)
                        _unvisited_alt_2883 = glam_release!(_unvisited_alt_2883, glam_args)
                        _unvisited_alt_2883 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_use_dense_2887, G, frontier, level, level_idx, unvisited, ) = kernel_eac4916fddab40e2bf18e928cd505457(unvisited, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_use_dense_2887, G, frontier, level, level_idx, _unvisited_alt_2883, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2894 = glam_release!(_unvisited_to_sparse_2894, glam_args)
                    end
                else
                    _unvisited_alt_2883 = glam_release!(_unvisited_alt_2883, glam_args)
                    _unvisited_alt_2883 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_use_dense_2887, G, frontier, level, level_idx, unvisited, ) = kernel_b4c6ca92e6054225b6173372f20e2bdf(level, _frontier_alt_2872, level_idx, unvisited, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _unvisited_use_dense_2887, G, frontier, _unvisited_alt_2883, finch_size(level, 0))
                end
            else
                _unvisited_in_dense_2885 = glam_release!(_unvisited_in_dense_2885, glam_args)
                _unvisited_size_2895 = glam_size(unvisited, 0)
                __unvisited_alt_2883_stored_2897 = glam_dimension_size(_unvisited_alt_2883, 0)
                _unvisited_est_2898 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2887 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_use_dense_2887, G, frontier, level, level_idx, unvisited, ) = kernel_f2b87670ad064168b3064dbbb3be8dc0(__unvisited_alt_2883_stored_2897, __frontier_alt_2872_size_3004, _unvisited_size_2895, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, G, frontier, level, level_idx, unvisited, _unvisited_est_2898, _unvisited_use_dense_2887)
                __frontier_alt_2872_size_3004 = glam_release!(__frontier_alt_2872_size_3004, glam_args)
                __unvisited_alt_2883_stored_2897 = glam_release!(__unvisited_alt_2883_stored_2897, glam_args)
                _unvisited_est_2898 = glam_release!(_unvisited_est_2898, glam_args)
                _unvisited_size_2895 = glam_release!(_unvisited_size_2895, glam_args)
                if _unvisited_use_dense_2887[]
                    _unvisited_nnz_count_2886 = glam_release!(_unvisited_nnz_count_2886, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(level, 0), ))
                    _unvisited_nnz_count_2886 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2886, ) = kernel_434563fb076c4346b787a8b2768b797c(level, _frontier_alt_2872, level_idx, _unvisited_alt_2883, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, G, frontier, unvisited, _unvisited_nnz_count_2886, finch_size(level, 0))
                    _unvisited_use_dense_2887 = glam_release!(_unvisited_use_dense_2887, glam_args)
                    _unvisited_stored_2899 = glam_nnz(unvisited, _unvisited_nnz_count_2886, 0)
                    _unvisited_size_2900 = glam_size(unvisited, 0)
                    _unvisited_use_dense_2887 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2901 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_to_sparse_2901, _unvisited_use_dense_2887, G, frontier, level, level_idx, unvisited, ) = kernel_27d3a90e2f704dcb9e8da70a37369f61(_unvisited_stored_2899, _unvisited_size_2900, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_2887, _unvisited_to_sparse_2901)
                    _unvisited_size_2900 = glam_release!(_unvisited_size_2900, glam_args)
                    _unvisited_stored_2899 = glam_release!(_unvisited_stored_2899, glam_args)
                    if _unvisited_to_sparse_2901[]
                        _unvisited_to_sparse_2901 = glam_release!(_unvisited_to_sparse_2901, glam_args)
                        _unvisited_alt_2883 = glam_release!(_unvisited_alt_2883, glam_args)
                        _unvisited_alt_2883 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_use_dense_2887, G, frontier, level, level_idx, unvisited, ) = kernel_eac4916fddab40e2bf18e928cd505457(unvisited, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_use_dense_2887, G, frontier, level, level_idx, _unvisited_alt_2883, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2901 = glam_release!(_unvisited_to_sparse_2901, glam_args)
                    end
                else
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_use_dense_2887, G, frontier, level, level_idx, unvisited, ) = kernel_6348c19e96e2416f9484a3e614fb3585(level, _frontier_alt_2872, level_idx, _unvisited_alt_2883, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _unvisited_use_dense_2887, G, frontier, unvisited, finch_size(level, 0))
                end
            end
            _unvisited_in_dense_2885 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, _unvisited_use_dense_2887, G, frontier, level, level_idx, unvisited, ) = kernel_6f5a7b7995c24fa9946395ae965ae8e8(_unvisited_use_dense_2887, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_2885)
            _frontier_stored_2862 = glam_nnz(_frontier_alt_2872, __frontier_alt_2872_nnz_count_2875, 0)
            _G_size_2863 = glam_size(G, 0)
            if _unvisited_use_dense_2887[]
                _unvisited_use_dense_2887 = glam_release!(_unvisited_use_dense_2887, glam_args)
                _unvisited_stored_2865 = glam_nnz(unvisited, _unvisited_nnz_count_2886, 0)
                __G_T_2861_size_2866 = glam_size(_G_T_2861, 0)
                _frontier_size_2868 = glam_size(_frontier_alt_2872, 0)
                _push_pull_cost_2869 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2870 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2871 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _push_pull_condition_2871, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_038627ddfc854aaaa1e98b9c12dbb1ce(_frontier_stored_2862, _G_size_2863, _G_stored_2864, _unvisited_stored_2865, __G_T_2861_size_2866, __G_T_2861_stored_2867, _frontier_size_2868, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _push_pull_cost_2869, _push_pull_cost_2870, _push_pull_condition_2871)
                __G_T_2861_size_2866 = glam_release!(__G_T_2861_size_2866, glam_args)
                _G_size_2863 = glam_release!(_G_size_2863, glam_args)
                _frontier_size_2868 = glam_release!(_frontier_size_2868, glam_args)
                _frontier_stored_2862 = glam_release!(_frontier_stored_2862, glam_args)
                _push_pull_cost_2869 = glam_release!(_push_pull_cost_2869, glam_args)
                _push_pull_cost_2870 = glam_release!(_push_pull_cost_2870, glam_args)
                _unvisited_stored_2865 = glam_release!(_unvisited_stored_2865, glam_args)
                if _push_pull_condition_2871[]
                    _push_pull_condition_2871 = glam_release!(_push_pull_condition_2871, glam_args)
                    ___frontier_2856_alt_2918_size_2923 = glam_size(__frontier_2856_alt_2918, 0)
                    __frontier_alt_2872_size_2924 = glam_size(_frontier_alt_2872, 0)
                    _G_size_2925 = glam_size(G, 0)
                    _unvisited_stored_2927 = glam_nnz(unvisited, _unvisited_nnz_count_2886, 0)
                    __frontier_2856_est_2928 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2856_use_dense_2922 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2922, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_818fe356fe4c4b1eb4bbbf81f815b035(__frontier_alt_2872_size_2924, _G_size_2925, _G_stored_2926, _unvisited_stored_2927, ___frontier_2856_alt_2918_size_2923, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_est_2928, __frontier_2856_use_dense_2922)
                    ___frontier_2856_alt_2918_size_2923 = glam_release!(___frontier_2856_alt_2918_size_2923, glam_args)
                    __frontier_2856_est_2928 = glam_release!(__frontier_2856_est_2928, glam_args)
                    __frontier_alt_2872_size_2924 = glam_release!(__frontier_alt_2872_size_2924, glam_args)
                    _G_size_2925 = glam_release!(_G_size_2925, glam_args)
                    _unvisited_stored_2927 = glam_release!(_unvisited_stored_2927, glam_args)
                    if __frontier_2856_use_dense_2922[]
                        ___frontier_2856_alt_2918_nnz_count_2921 = glam_release!(___frontier_2856_alt_2918_nnz_count_2921, glam_args)
                        __frontier_2856_alt_2918 = glam_release!(__frontier_2856_alt_2918, glam_args)
                        __frontier_2856_alt_2918 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2856_alt_2918_nnz_count_2921 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ___frontier_2856_alt_2918_nnz_count_2921, ) = kernel_8c4143e5d0914776992b4725c7542a3b(_frontier_alt_2872, G, unvisited, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _unvisited_alt_2883, _unvisited_in_dense_2885, frontier, level, level_idx, __frontier_2856_alt_2918, ___frontier_2856_alt_2918_nnz_count_2921, finch_size(_frontier_alt_2872, 0), finch_size(G, 1))
                        __frontier_2856_use_dense_2922 = glam_release!(__frontier_2856_use_dense_2922, glam_args)
                        ___frontier_2856_alt_2918_stored_2929 = glam_nnz(__frontier_2856_alt_2918, ___frontier_2856_alt_2918_nnz_count_2921, 0)
                        ___frontier_2856_alt_2918_size_2930 = glam_size(__frontier_2856_alt_2918, 0)
                        __frontier_2856_use_dense_2922 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2856_to_sparse_2931 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_to_sparse_2931, __frontier_2856_use_dense_2922, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_8ca46845b8ec4d0293387de775c9e7b0(___frontier_2856_alt_2918_stored_2929, ___frontier_2856_alt_2918_size_2930, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_use_dense_2922, __frontier_2856_to_sparse_2931)
                        ___frontier_2856_alt_2918_size_2930 = glam_release!(___frontier_2856_alt_2918_size_2930, glam_args)
                        ___frontier_2856_alt_2918_stored_2929 = glam_release!(___frontier_2856_alt_2918_stored_2929, glam_args)
                        if __frontier_2856_to_sparse_2931[]
                            __frontier_2856_to_sparse_2931 = glam_release!(__frontier_2856_to_sparse_2931, glam_args)
                            _frontier_2856 = glam_release!(_frontier_2856, glam_args)
                            _frontier_2856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2856_alt_2918, 0), ))
                            (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2922, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_508e0c3ebdea41b0b37a7ef673b4f113(__frontier_2856_alt_2918, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_use_dense_2922, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _frontier_2856, finch_size(__frontier_2856_alt_2918, 0))
                        else
                            __frontier_2856_to_sparse_2931 = glam_release!(__frontier_2856_to_sparse_2931, glam_args)
                        end
                    else
                        _frontier_2856 = glam_release!(_frontier_2856, glam_args)
                        _frontier_2856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2922, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_fe20daf53db745139c6967e9eda8b7b0(_frontier_alt_2872, G, unvisited, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2922, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _unvisited_alt_2883, _unvisited_in_dense_2885, frontier, level, level_idx, _frontier_2856, finch_size(_frontier_alt_2872, 0), finch_size(G, 1))
                    end
                    __frontier_2856_in_dense_2920 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_16b88060a92044da9f2f605b9acb7f2b(__frontier_2856_use_dense_2922, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_in_dense_2920)
                    __frontier_2856_use_dense_2922 = glam_release!(__frontier_2856_use_dense_2922, glam_args)
                else
                    _push_pull_condition_2871 = glam_release!(_push_pull_condition_2871, glam_args)
                    ___frontier_2856_alt_2918_size_2933 = glam_size(__frontier_2856_alt_2918, 0)
                    __G_T_2861_size_2934 = glam_size(_G_T_2861, 0)
                    _unvisited_stored_2935 = glam_nnz(unvisited, _unvisited_nnz_count_2886, 0)
                    __frontier_alt_2872_size_2936 = glam_size(_frontier_alt_2872, 0)
                    __frontier_2856_est_2938 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2856_use_dense_2932 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2932, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_af86c90143b44fd097809071fdfe2aa3(__G_T_2861_size_2934, _unvisited_stored_2935, __frontier_alt_2872_size_2936, __G_T_2861_stored_2937, ___frontier_2856_alt_2918_size_2933, __G_T_2861_stored_2867, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_est_2938, __frontier_2856_use_dense_2932)
                    ___frontier_2856_alt_2918_size_2933 = glam_release!(___frontier_2856_alt_2918_size_2933, glam_args)
                    __G_T_2861_size_2934 = glam_release!(__G_T_2861_size_2934, glam_args)
                    __frontier_2856_est_2938 = glam_release!(__frontier_2856_est_2938, glam_args)
                    __frontier_alt_2872_size_2936 = glam_release!(__frontier_alt_2872_size_2936, glam_args)
                    _unvisited_stored_2935 = glam_release!(_unvisited_stored_2935, glam_args)
                    if __frontier_2856_use_dense_2932[]
                        ___frontier_2856_alt_2918_nnz_count_2921 = glam_release!(___frontier_2856_alt_2918_nnz_count_2921, glam_args)
                        __frontier_2856_alt_2918 = glam_release!(__frontier_2856_alt_2918, glam_args)
                        __frontier_2856_alt_2918 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2861, 0), ))
                        ___frontier_2856_alt_2918_nnz_count_2921 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_4260 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ___frontier_2856_alt_2918_nnz_count_2921, ) = kernel_a5c743a8f50e480a9cece01c982aefad(_frontier_alt_2872, _G_T_2861, unvisited, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, __frontier_2856_alt_2918, ___frontier_2856_alt_2918_nnz_count_2921, _short_circuit_4260, finch_size(_frontier_alt_2872, 0), finch_size(_G_T_2861, 0))
                        __frontier_2856_use_dense_2932 = glam_release!(__frontier_2856_use_dense_2932, glam_args)
                        _short_circuit_4260 = glam_release!(_short_circuit_4260, glam_args)
                        ___frontier_2856_alt_2918_stored_2939 = glam_nnz(__frontier_2856_alt_2918, ___frontier_2856_alt_2918_nnz_count_2921, 0)
                        ___frontier_2856_alt_2918_size_2940 = glam_size(__frontier_2856_alt_2918, 0)
                        __frontier_2856_use_dense_2932 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2856_to_sparse_2941 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_to_sparse_2941, __frontier_2856_use_dense_2932, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_8ca46845b8ec4d0293387de775c9e7b0(___frontier_2856_alt_2918_stored_2939, ___frontier_2856_alt_2918_size_2940, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_use_dense_2932, __frontier_2856_to_sparse_2941)
                        ___frontier_2856_alt_2918_size_2940 = glam_release!(___frontier_2856_alt_2918_size_2940, glam_args)
                        ___frontier_2856_alt_2918_stored_2939 = glam_release!(___frontier_2856_alt_2918_stored_2939, glam_args)
                        if __frontier_2856_to_sparse_2941[]
                            __frontier_2856_to_sparse_2941 = glam_release!(__frontier_2856_to_sparse_2941, glam_args)
                            _frontier_2856 = glam_release!(_frontier_2856, glam_args)
                            _frontier_2856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2856_alt_2918, 0), ))
                            (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2932, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_508e0c3ebdea41b0b37a7ef673b4f113(__frontier_2856_alt_2918, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_use_dense_2932, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _frontier_2856, finch_size(__frontier_2856_alt_2918, 0))
                        else
                            __frontier_2856_to_sparse_2941 = glam_release!(__frontier_2856_to_sparse_2941, glam_args)
                        end
                    else
                        _frontier_2856 = glam_release!(_frontier_2856, glam_args)
                        _frontier_2856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2861, 0), ))
                        _short_circuit_4320 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2932, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_91389b8a23e44e1090b9caf1c3b6d39e(_frontier_alt_2872, _G_T_2861, unvisited, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2932, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, _frontier_2856, _short_circuit_4320, finch_size(_frontier_alt_2872, 0), finch_size(_G_T_2861, 0))
                        _short_circuit_4320 = glam_release!(_short_circuit_4320, glam_args)
                    end
                    __frontier_2856_in_dense_2920 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_16b88060a92044da9f2f605b9acb7f2b(__frontier_2856_use_dense_2932, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_in_dense_2920)
                    __frontier_2856_use_dense_2932 = glam_release!(__frontier_2856_use_dense_2932, glam_args)
                end
            else
                _unvisited_use_dense_2887 = glam_release!(_unvisited_use_dense_2887, glam_args)
                _unvisited_stored_2865 = glam_dimension_size(_unvisited_alt_2883, 0)
                __G_T_2861_size_2866 = glam_size(_G_T_2861, 0)
                _frontier_size_2868 = glam_size(_frontier_alt_2872, 0)
                _push_pull_cost_2869 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2870 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2871 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _push_pull_condition_2871, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_038627ddfc854aaaa1e98b9c12dbb1ce(_frontier_stored_2862, _G_size_2863, _G_stored_2864, _unvisited_stored_2865, __G_T_2861_size_2866, __G_T_2861_stored_2867, _frontier_size_2868, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _push_pull_cost_2869, _push_pull_cost_2870, _push_pull_condition_2871)
                __G_T_2861_size_2866 = glam_release!(__G_T_2861_size_2866, glam_args)
                _G_size_2863 = glam_release!(_G_size_2863, glam_args)
                _frontier_size_2868 = glam_release!(_frontier_size_2868, glam_args)
                _frontier_stored_2862 = glam_release!(_frontier_stored_2862, glam_args)
                _push_pull_cost_2869 = glam_release!(_push_pull_cost_2869, glam_args)
                _push_pull_cost_2870 = glam_release!(_push_pull_cost_2870, glam_args)
                _unvisited_stored_2865 = glam_release!(_unvisited_stored_2865, glam_args)
                if _push_pull_condition_2871[]
                    _push_pull_condition_2871 = glam_release!(_push_pull_condition_2871, glam_args)
                    ___frontier_2856_alt_2918_size_2943 = glam_size(__frontier_2856_alt_2918, 0)
                    __frontier_alt_2872_size_2944 = glam_size(_frontier_alt_2872, 0)
                    _G_size_2945 = glam_size(G, 0)
                    __unvisited_alt_2883_stored_2947 = glam_dimension_size(_unvisited_alt_2883, 0)
                    __frontier_2856_est_2948 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2856_use_dense_2942 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2942, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_fe9129da08fb44c282a4e16c79b6e98b(__frontier_alt_2872_size_2944, _G_size_2945, _G_stored_2946, __unvisited_alt_2883_stored_2947, ___frontier_2856_alt_2918_size_2943, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_est_2948, __frontier_2856_use_dense_2942)
                    ___frontier_2856_alt_2918_size_2943 = glam_release!(___frontier_2856_alt_2918_size_2943, glam_args)
                    __frontier_2856_est_2948 = glam_release!(__frontier_2856_est_2948, glam_args)
                    __frontier_alt_2872_size_2944 = glam_release!(__frontier_alt_2872_size_2944, glam_args)
                    __unvisited_alt_2883_stored_2947 = glam_release!(__unvisited_alt_2883_stored_2947, glam_args)
                    _G_size_2945 = glam_release!(_G_size_2945, glam_args)
                    if __frontier_2856_use_dense_2942[]
                        ___frontier_2856_alt_2918_nnz_count_2921 = glam_release!(___frontier_2856_alt_2918_nnz_count_2921, glam_args)
                        __frontier_2856_alt_2918 = glam_release!(__frontier_2856_alt_2918, glam_args)
                        __frontier_2856_alt_2918 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2856_alt_2918_nnz_count_2921 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ___frontier_2856_alt_2918_nnz_count_2921, ) = kernel_bd86b3f686a04d3dac72a8d8a4dbbad6(_frontier_alt_2872, G, _unvisited_alt_2883, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _unvisited_in_dense_2885, frontier, level, level_idx, unvisited, __frontier_2856_alt_2918, ___frontier_2856_alt_2918_nnz_count_2921, finch_size(_frontier_alt_2872, 0), finch_size(G, 1))
                        __frontier_2856_use_dense_2942 = glam_release!(__frontier_2856_use_dense_2942, glam_args)
                        ___frontier_2856_alt_2918_stored_2949 = glam_nnz(__frontier_2856_alt_2918, ___frontier_2856_alt_2918_nnz_count_2921, 0)
                        ___frontier_2856_alt_2918_size_2950 = glam_size(__frontier_2856_alt_2918, 0)
                        __frontier_2856_use_dense_2942 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2856_to_sparse_2951 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_to_sparse_2951, __frontier_2856_use_dense_2942, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_8ca46845b8ec4d0293387de775c9e7b0(___frontier_2856_alt_2918_stored_2949, ___frontier_2856_alt_2918_size_2950, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_use_dense_2942, __frontier_2856_to_sparse_2951)
                        ___frontier_2856_alt_2918_size_2950 = glam_release!(___frontier_2856_alt_2918_size_2950, glam_args)
                        ___frontier_2856_alt_2918_stored_2949 = glam_release!(___frontier_2856_alt_2918_stored_2949, glam_args)
                        if __frontier_2856_to_sparse_2951[]
                            __frontier_2856_to_sparse_2951 = glam_release!(__frontier_2856_to_sparse_2951, glam_args)
                            _frontier_2856 = glam_release!(_frontier_2856, glam_args)
                            _frontier_2856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2856_alt_2918, 0), ))
                            (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2942, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_508e0c3ebdea41b0b37a7ef673b4f113(__frontier_2856_alt_2918, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_use_dense_2942, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _frontier_2856, finch_size(__frontier_2856_alt_2918, 0))
                        else
                            __frontier_2856_to_sparse_2951 = glam_release!(__frontier_2856_to_sparse_2951, glam_args)
                        end
                    else
                        _frontier_2856 = glam_release!(_frontier_2856, glam_args)
                        _frontier_2856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2942, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_357d0e743b9f4506b8dc289d026ec16d(_frontier_alt_2872, G, _unvisited_alt_2883, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2942, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _unvisited_in_dense_2885, frontier, level, level_idx, unvisited, _frontier_2856, finch_size(_frontier_alt_2872, 0), finch_size(G, 1))
                    end
                    __frontier_2856_in_dense_2920 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_16b88060a92044da9f2f605b9acb7f2b(__frontier_2856_use_dense_2942, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_in_dense_2920)
                    __frontier_2856_use_dense_2942 = glam_release!(__frontier_2856_use_dense_2942, glam_args)
                else
                    _push_pull_condition_2871 = glam_release!(_push_pull_condition_2871, glam_args)
                    ___frontier_2856_alt_2918_size_2953 = glam_size(__frontier_2856_alt_2918, 0)
                    __G_T_2861_size_2954 = glam_size(_G_T_2861, 0)
                    __unvisited_alt_2883_stored_2955 = glam_dimension_size(_unvisited_alt_2883, 0)
                    __frontier_alt_2872_size_2956 = glam_size(_frontier_alt_2872, 0)
                    __frontier_2856_est_2958 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2856_use_dense_2952 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2952, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_6cbe6f24af7c4101993a944f0a7c8e15(__G_T_2861_size_2954, __unvisited_alt_2883_stored_2955, __frontier_alt_2872_size_2956, __G_T_2861_stored_2957, ___frontier_2856_alt_2918_size_2953, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_est_2958, __frontier_2856_use_dense_2952)
                    ___frontier_2856_alt_2918_size_2953 = glam_release!(___frontier_2856_alt_2918_size_2953, glam_args)
                    __G_T_2861_size_2954 = glam_release!(__G_T_2861_size_2954, glam_args)
                    __frontier_2856_est_2958 = glam_release!(__frontier_2856_est_2958, glam_args)
                    __frontier_alt_2872_size_2956 = glam_release!(__frontier_alt_2872_size_2956, glam_args)
                    __unvisited_alt_2883_stored_2955 = glam_release!(__unvisited_alt_2883_stored_2955, glam_args)
                    if __frontier_2856_use_dense_2952[]
                        ___frontier_2856_alt_2918_nnz_count_2921 = glam_release!(___frontier_2856_alt_2918_nnz_count_2921, glam_args)
                        __frontier_2856_alt_2918 = glam_release!(__frontier_2856_alt_2918, glam_args)
                        __frontier_2856_alt_2918 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2861, 0), ))
                        ___frontier_2856_alt_2918_nnz_count_2921 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_5042 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ___frontier_2856_alt_2918_nnz_count_2921, ) = kernel_d73313ece75c46debcc6d488b3fb43f8(_frontier_alt_2872, _G_T_2861, _unvisited_alt_2883, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_alt_2918, ___frontier_2856_alt_2918_nnz_count_2921, _short_circuit_5042, finch_size(_frontier_alt_2872, 0), finch_size(_G_T_2861, 0))
                        __frontier_2856_use_dense_2952 = glam_release!(__frontier_2856_use_dense_2952, glam_args)
                        _short_circuit_5042 = glam_release!(_short_circuit_5042, glam_args)
                        ___frontier_2856_alt_2918_stored_2959 = glam_nnz(__frontier_2856_alt_2918, ___frontier_2856_alt_2918_nnz_count_2921, 0)
                        ___frontier_2856_alt_2918_size_2960 = glam_size(__frontier_2856_alt_2918, 0)
                        __frontier_2856_use_dense_2952 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2856_to_sparse_2961 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_to_sparse_2961, __frontier_2856_use_dense_2952, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_8ca46845b8ec4d0293387de775c9e7b0(___frontier_2856_alt_2918_stored_2959, ___frontier_2856_alt_2918_size_2960, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_use_dense_2952, __frontier_2856_to_sparse_2961)
                        ___frontier_2856_alt_2918_size_2960 = glam_release!(___frontier_2856_alt_2918_size_2960, glam_args)
                        ___frontier_2856_alt_2918_stored_2959 = glam_release!(___frontier_2856_alt_2918_stored_2959, glam_args)
                        if __frontier_2856_to_sparse_2961[]
                            __frontier_2856_to_sparse_2961 = glam_release!(__frontier_2856_to_sparse_2961, glam_args)
                            _frontier_2856 = glam_release!(_frontier_2856, glam_args)
                            _frontier_2856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2856_alt_2918, 0), ))
                            (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2952, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_508e0c3ebdea41b0b37a7ef673b4f113(__frontier_2856_alt_2918, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_use_dense_2952, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _frontier_2856, finch_size(__frontier_2856_alt_2918, 0))
                        else
                            __frontier_2856_to_sparse_2961 = glam_release!(__frontier_2856_to_sparse_2961, glam_args)
                        end
                    else
                        _frontier_2856 = glam_release!(_frontier_2856, glam_args)
                        _frontier_2856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2861, 0), ))
                        _short_circuit_5102 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2952, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_0207d7c8946648e09450914a8872a217(_frontier_alt_2872, _G_T_2861, _unvisited_alt_2883, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2952, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _frontier_2856, _short_circuit_5102, finch_size(_frontier_alt_2872, 0), finch_size(_G_T_2861, 0))
                        _short_circuit_5102 = glam_release!(_short_circuit_5102, glam_args)
                    end
                    __frontier_2856_in_dense_2920 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_16b88060a92044da9f2f605b9acb7f2b(__frontier_2856_use_dense_2952, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_in_dense_2920)
                    __frontier_2856_use_dense_2952 = glam_release!(__frontier_2856_use_dense_2952, glam_args)
                end
            end
        else
            _frontier_in_dense_2874 = glam_release!(_frontier_in_dense_2874, glam_args)
            _frontier_size_3005 = glam_size(frontier, 0)
            _frontier_stored_3006 = glam_dimension_size(frontier, 0)
            if _unvisited_in_dense_2885[]
                _unvisited_in_dense_2885 = glam_release!(_unvisited_in_dense_2885, glam_args)
                _unvisited_size_2903 = glam_size(unvisited, 0)
                __semiring_operand_2859_size_2904 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __semiring_operand_2859_size_2904, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_size_2903, G, frontier, level, level_idx, unvisited, ) = kernel_3098e64e6fc849c494996e1bb6efd0d3(_frontier_size_3005, _frontier_stored_3006, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_size_2903, G, frontier, level, level_idx, unvisited, __semiring_operand_2859_size_2904)
                _frontier_size_3005 = glam_release!(_frontier_size_3005, glam_args)
                _frontier_stored_3006 = glam_release!(_frontier_stored_3006, glam_args)
                _unvisited_stored_2905 = glam_nnz(unvisited, _unvisited_nnz_count_2886, 0)
                _unvisited_est_2906 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2902 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_use_dense_2902, G, frontier, level, level_idx, unvisited, ) = kernel_a85080b4d70c44db890b5a30acedbef2(_unvisited_stored_2905, __semiring_operand_2859_size_2904, _unvisited_size_2903, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, G, frontier, level, level_idx, unvisited, _unvisited_est_2906, _unvisited_use_dense_2902)
                __semiring_operand_2859_size_2904 = glam_release!(__semiring_operand_2859_size_2904, glam_args)
                _unvisited_est_2906 = glam_release!(_unvisited_est_2906, glam_args)
                _unvisited_size_2903 = glam_release!(_unvisited_size_2903, glam_args)
                _unvisited_stored_2905 = glam_release!(_unvisited_stored_2905, glam_args)
                if _unvisited_use_dense_2902[]
                    _unvisited_nnz_delta_5511 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2886, ) = kernel_8e899a717f444c0d8894f44b18a007fd(level, frontier, level_idx, unvisited, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, G, _unvisited_nnz_count_2886, _unvisited_nnz_delta_5511, finch_size(level, 0))
                    _unvisited_nnz_delta_5511 = glam_release!(_unvisited_nnz_delta_5511, glam_args)
                    _unvisited_use_dense_2902 = glam_release!(_unvisited_use_dense_2902, glam_args)
                    _unvisited_stored_2907 = glam_nnz(unvisited, _unvisited_nnz_count_2886, 0)
                    _unvisited_size_2908 = glam_size(unvisited, 0)
                    _unvisited_use_dense_2902 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2909 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_to_sparse_2909, _unvisited_use_dense_2902, G, frontier, level, level_idx, unvisited, ) = kernel_27d3a90e2f704dcb9e8da70a37369f61(_unvisited_stored_2907, _unvisited_size_2908, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_2902, _unvisited_to_sparse_2909)
                    _unvisited_size_2908 = glam_release!(_unvisited_size_2908, glam_args)
                    _unvisited_stored_2907 = glam_release!(_unvisited_stored_2907, glam_args)
                    if _unvisited_to_sparse_2909[]
                        _unvisited_to_sparse_2909 = glam_release!(_unvisited_to_sparse_2909, glam_args)
                        _unvisited_alt_2883 = glam_release!(_unvisited_alt_2883, glam_args)
                        _unvisited_alt_2883 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_use_dense_2902, G, frontier, level, level_idx, unvisited, ) = kernel_eac4916fddab40e2bf18e928cd505457(unvisited, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_use_dense_2902, G, frontier, level, level_idx, _unvisited_alt_2883, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2909 = glam_release!(_unvisited_to_sparse_2909, glam_args)
                    end
                else
                    _unvisited_alt_2883 = glam_release!(_unvisited_alt_2883, glam_args)
                    _unvisited_alt_2883 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_use_dense_2902, G, frontier, level, level_idx, unvisited, ) = kernel_fc1bbe89e51140a6a6ee254d89087a09(level, frontier, level_idx, unvisited, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_use_dense_2902, G, _unvisited_alt_2883, finch_size(level, 0))
                end
            else
                _unvisited_in_dense_2885 = glam_release!(_unvisited_in_dense_2885, glam_args)
                _unvisited_size_2910 = glam_size(unvisited, 0)
                __semiring_operand_2859_size_2911 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __semiring_operand_2859_size_2911, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_size_2910, G, frontier, level, level_idx, unvisited, ) = kernel_3098e64e6fc849c494996e1bb6efd0d3(_frontier_size_3005, _frontier_stored_3006, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_size_2910, G, frontier, level, level_idx, unvisited, __semiring_operand_2859_size_2911)
                _frontier_size_3005 = glam_release!(_frontier_size_3005, glam_args)
                _frontier_stored_3006 = glam_release!(_frontier_stored_3006, glam_args)
                __unvisited_alt_2883_stored_2912 = glam_dimension_size(_unvisited_alt_2883, 0)
                _unvisited_est_2913 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2902 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_use_dense_2902, G, frontier, level, level_idx, unvisited, ) = kernel_a85080b4d70c44db890b5a30acedbef2(__unvisited_alt_2883_stored_2912, __semiring_operand_2859_size_2911, _unvisited_size_2910, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, G, frontier, level, level_idx, unvisited, _unvisited_est_2913, _unvisited_use_dense_2902)
                __semiring_operand_2859_size_2911 = glam_release!(__semiring_operand_2859_size_2911, glam_args)
                __unvisited_alt_2883_stored_2912 = glam_release!(__unvisited_alt_2883_stored_2912, glam_args)
                _unvisited_est_2913 = glam_release!(_unvisited_est_2913, glam_args)
                _unvisited_size_2910 = glam_release!(_unvisited_size_2910, glam_args)
                if _unvisited_use_dense_2902[]
                    _unvisited_nnz_count_2886 = glam_release!(_unvisited_nnz_count_2886, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(level, 0), ))
                    _unvisited_nnz_count_2886 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2886, ) = kernel_0be35ec5b6f94eda985dd2963c26ed89(level, frontier, level_idx, _unvisited_alt_2883, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, G, unvisited, _unvisited_nnz_count_2886, finch_size(level, 0))
                    _unvisited_use_dense_2902 = glam_release!(_unvisited_use_dense_2902, glam_args)
                    _unvisited_stored_2914 = glam_nnz(unvisited, _unvisited_nnz_count_2886, 0)
                    _unvisited_size_2915 = glam_size(unvisited, 0)
                    _unvisited_use_dense_2902 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2916 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_to_sparse_2916, _unvisited_use_dense_2902, G, frontier, level, level_idx, unvisited, ) = kernel_27d3a90e2f704dcb9e8da70a37369f61(_unvisited_stored_2914, _unvisited_size_2915, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_2902, _unvisited_to_sparse_2916)
                    _unvisited_size_2915 = glam_release!(_unvisited_size_2915, glam_args)
                    _unvisited_stored_2914 = glam_release!(_unvisited_stored_2914, glam_args)
                    if _unvisited_to_sparse_2916[]
                        _unvisited_to_sparse_2916 = glam_release!(_unvisited_to_sparse_2916, glam_args)
                        _unvisited_alt_2883 = glam_release!(_unvisited_alt_2883, glam_args)
                        _unvisited_alt_2883 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_use_dense_2902, G, frontier, level, level_idx, unvisited, ) = kernel_eac4916fddab40e2bf18e928cd505457(unvisited, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_use_dense_2902, G, frontier, level, level_idx, _unvisited_alt_2883, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2916 = glam_release!(_unvisited_to_sparse_2916, glam_args)
                    end
                else
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_use_dense_2902, G, frontier, level, level_idx, unvisited, ) = kernel_34c533c539104d3aa23656fa8155fbf6(level, frontier, level_idx, _unvisited_alt_2883, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_use_dense_2902, G, unvisited, finch_size(level, 0))
                end
            end
            _unvisited_in_dense_2885 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, _unvisited_use_dense_2902, G, frontier, level, level_idx, unvisited, ) = kernel_6f5a7b7995c24fa9946395ae965ae8e8(_unvisited_use_dense_2902, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_2885)
            _frontier_stored_2862 = glam_dimension_size(frontier, 0)
            _G_size_2863 = glam_size(G, 0)
            if _unvisited_use_dense_2902[]
                _unvisited_use_dense_2902 = glam_release!(_unvisited_use_dense_2902, glam_args)
                _unvisited_stored_2865 = glam_nnz(unvisited, _unvisited_nnz_count_2886, 0)
                __G_T_2861_size_2866 = glam_size(_G_T_2861, 0)
                _frontier_size_2868 = glam_size(frontier, 0)
                _push_pull_cost_2869 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2870 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2871 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _push_pull_condition_2871, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_038627ddfc854aaaa1e98b9c12dbb1ce(_frontier_stored_2862, _G_size_2863, _G_stored_2864, _unvisited_stored_2865, __G_T_2861_size_2866, __G_T_2861_stored_2867, _frontier_size_2868, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _push_pull_cost_2869, _push_pull_cost_2870, _push_pull_condition_2871)
                __G_T_2861_size_2866 = glam_release!(__G_T_2861_size_2866, glam_args)
                _G_size_2863 = glam_release!(_G_size_2863, glam_args)
                _frontier_size_2868 = glam_release!(_frontier_size_2868, glam_args)
                _frontier_stored_2862 = glam_release!(_frontier_stored_2862, glam_args)
                _push_pull_cost_2869 = glam_release!(_push_pull_cost_2869, glam_args)
                _push_pull_cost_2870 = glam_release!(_push_pull_cost_2870, glam_args)
                _unvisited_stored_2865 = glam_release!(_unvisited_stored_2865, glam_args)
                if _push_pull_condition_2871[]
                    _push_pull_condition_2871 = glam_release!(_push_pull_condition_2871, glam_args)
                    ___frontier_2856_alt_2918_size_2963 = glam_size(__frontier_2856_alt_2918, 0)
                    _frontier_stored_2964 = glam_dimension_size(frontier, 0)
                    _G_size_2965 = glam_size(G, 0)
                    _unvisited_stored_2967 = glam_nnz(unvisited, _unvisited_nnz_count_2886, 0)
                    __frontier_2856_est_2968 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2856_use_dense_2962 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2962, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_e3c2081993974d8baf286c41dedf41dc(_frontier_stored_2964, _G_size_2965, _G_stored_2966, _unvisited_stored_2967, ___frontier_2856_alt_2918_size_2963, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_est_2968, __frontier_2856_use_dense_2962)
                    ___frontier_2856_alt_2918_size_2963 = glam_release!(___frontier_2856_alt_2918_size_2963, glam_args)
                    __frontier_2856_est_2968 = glam_release!(__frontier_2856_est_2968, glam_args)
                    _G_size_2965 = glam_release!(_G_size_2965, glam_args)
                    _frontier_stored_2964 = glam_release!(_frontier_stored_2964, glam_args)
                    _unvisited_stored_2967 = glam_release!(_unvisited_stored_2967, glam_args)
                    if __frontier_2856_use_dense_2962[]
                        ___frontier_2856_alt_2918_nnz_count_2921 = glam_release!(___frontier_2856_alt_2918_nnz_count_2921, glam_args)
                        __frontier_2856_alt_2918 = glam_release!(__frontier_2856_alt_2918, glam_args)
                        __frontier_2856_alt_2918 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2856_alt_2918_nnz_count_2921 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ___frontier_2856_alt_2918_nnz_count_2921, ) = kernel_6734cbf1e7f2453b93860cc3735561af(frontier, G, unvisited, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, level, level_idx, __frontier_2856_alt_2918, ___frontier_2856_alt_2918_nnz_count_2921, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_2856_use_dense_2962 = glam_release!(__frontier_2856_use_dense_2962, glam_args)
                        ___frontier_2856_alt_2918_stored_2969 = glam_nnz(__frontier_2856_alt_2918, ___frontier_2856_alt_2918_nnz_count_2921, 0)
                        ___frontier_2856_alt_2918_size_2970 = glam_size(__frontier_2856_alt_2918, 0)
                        __frontier_2856_use_dense_2962 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2856_to_sparse_2971 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_to_sparse_2971, __frontier_2856_use_dense_2962, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_8ca46845b8ec4d0293387de775c9e7b0(___frontier_2856_alt_2918_stored_2969, ___frontier_2856_alt_2918_size_2970, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_use_dense_2962, __frontier_2856_to_sparse_2971)
                        ___frontier_2856_alt_2918_size_2970 = glam_release!(___frontier_2856_alt_2918_size_2970, glam_args)
                        ___frontier_2856_alt_2918_stored_2969 = glam_release!(___frontier_2856_alt_2918_stored_2969, glam_args)
                        if __frontier_2856_to_sparse_2971[]
                            __frontier_2856_to_sparse_2971 = glam_release!(__frontier_2856_to_sparse_2971, glam_args)
                            _frontier_2856 = glam_release!(_frontier_2856, glam_args)
                            _frontier_2856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2856_alt_2918, 0), ))
                            (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2962, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_508e0c3ebdea41b0b37a7ef673b4f113(__frontier_2856_alt_2918, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_use_dense_2962, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _frontier_2856, finch_size(__frontier_2856_alt_2918, 0))
                        else
                            __frontier_2856_to_sparse_2971 = glam_release!(__frontier_2856_to_sparse_2971, glam_args)
                        end
                    else
                        _frontier_2856 = glam_release!(_frontier_2856, glam_args)
                        _frontier_2856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2962, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_901ee8a6dd5d40a0bc51ba3e29b06250(frontier, G, unvisited, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2962, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, level, level_idx, _frontier_2856, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    __frontier_2856_in_dense_2920 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_16b88060a92044da9f2f605b9acb7f2b(__frontier_2856_use_dense_2962, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_in_dense_2920)
                    __frontier_2856_use_dense_2962 = glam_release!(__frontier_2856_use_dense_2962, glam_args)
                else
                    _push_pull_condition_2871 = glam_release!(_push_pull_condition_2871, glam_args)
                    ___frontier_2856_alt_2918_size_2973 = glam_size(__frontier_2856_alt_2918, 0)
                    __G_T_2861_size_2974 = glam_size(_G_T_2861, 0)
                    _unvisited_stored_2975 = glam_nnz(unvisited, _unvisited_nnz_count_2886, 0)
                    _frontier_stored_2976 = glam_dimension_size(frontier, 0)
                    _frontier_size_2978 = glam_size(frontier, 0)
                    __frontier_2856_est_2979 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2856_use_dense_2972 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2972, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_eb5c8ebc895942c58149511d9005f3ab(__G_T_2861_size_2974, _unvisited_stored_2975, _frontier_stored_2976, __G_T_2861_stored_2977, _frontier_size_2978, ___frontier_2856_alt_2918_size_2973, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_est_2979, __frontier_2856_use_dense_2972)
                    ___frontier_2856_alt_2918_size_2973 = glam_release!(___frontier_2856_alt_2918_size_2973, glam_args)
                    __G_T_2861_size_2974 = glam_release!(__G_T_2861_size_2974, glam_args)
                    __frontier_2856_est_2979 = glam_release!(__frontier_2856_est_2979, glam_args)
                    _frontier_size_2978 = glam_release!(_frontier_size_2978, glam_args)
                    _frontier_stored_2976 = glam_release!(_frontier_stored_2976, glam_args)
                    _unvisited_stored_2975 = glam_release!(_unvisited_stored_2975, glam_args)
                    if __frontier_2856_use_dense_2972[]
                        ___frontier_2856_alt_2918_nnz_count_2921 = glam_release!(___frontier_2856_alt_2918_nnz_count_2921, glam_args)
                        __frontier_2856_alt_2918 = glam_release!(__frontier_2856_alt_2918, glam_args)
                        __frontier_2856_alt_2918 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2861, 0), ))
                        ___frontier_2856_alt_2918_nnz_count_2921 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_6571 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ___frontier_2856_alt_2918_nnz_count_2921, ) = kernel_afd626222a814da5a958cc86044a27ea(frontier, _G_T_2861, unvisited, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, level, level_idx, __frontier_2856_alt_2918, ___frontier_2856_alt_2918_nnz_count_2921, _short_circuit_6571, finch_size(frontier, 0), finch_size(_G_T_2861, 0))
                        __frontier_2856_use_dense_2972 = glam_release!(__frontier_2856_use_dense_2972, glam_args)
                        _short_circuit_6571 = glam_release!(_short_circuit_6571, glam_args)
                        ___frontier_2856_alt_2918_stored_2980 = glam_nnz(__frontier_2856_alt_2918, ___frontier_2856_alt_2918_nnz_count_2921, 0)
                        ___frontier_2856_alt_2918_size_2981 = glam_size(__frontier_2856_alt_2918, 0)
                        __frontier_2856_use_dense_2972 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2856_to_sparse_2982 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_to_sparse_2982, __frontier_2856_use_dense_2972, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_8ca46845b8ec4d0293387de775c9e7b0(___frontier_2856_alt_2918_stored_2980, ___frontier_2856_alt_2918_size_2981, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_use_dense_2972, __frontier_2856_to_sparse_2982)
                        ___frontier_2856_alt_2918_size_2981 = glam_release!(___frontier_2856_alt_2918_size_2981, glam_args)
                        ___frontier_2856_alt_2918_stored_2980 = glam_release!(___frontier_2856_alt_2918_stored_2980, glam_args)
                        if __frontier_2856_to_sparse_2982[]
                            __frontier_2856_to_sparse_2982 = glam_release!(__frontier_2856_to_sparse_2982, glam_args)
                            _frontier_2856 = glam_release!(_frontier_2856, glam_args)
                            _frontier_2856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2856_alt_2918, 0), ))
                            (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2972, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_508e0c3ebdea41b0b37a7ef673b4f113(__frontier_2856_alt_2918, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_use_dense_2972, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _frontier_2856, finch_size(__frontier_2856_alt_2918, 0))
                        else
                            __frontier_2856_to_sparse_2982 = glam_release!(__frontier_2856_to_sparse_2982, glam_args)
                        end
                    else
                        _frontier_2856 = glam_release!(_frontier_2856, glam_args)
                        _frontier_2856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2861, 0), ))
                        _short_circuit_6631 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2972, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_6f1615e2005b4cb891615f51ef15cce2(frontier, _G_T_2861, unvisited, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2972, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, level, level_idx, _frontier_2856, _short_circuit_6631, finch_size(frontier, 0), finch_size(_G_T_2861, 0))
                        _short_circuit_6631 = glam_release!(_short_circuit_6631, glam_args)
                    end
                    __frontier_2856_in_dense_2920 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_16b88060a92044da9f2f605b9acb7f2b(__frontier_2856_use_dense_2972, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_in_dense_2920)
                    __frontier_2856_use_dense_2972 = glam_release!(__frontier_2856_use_dense_2972, glam_args)
                end
            else
                _unvisited_use_dense_2902 = glam_release!(_unvisited_use_dense_2902, glam_args)
                _unvisited_stored_2865 = glam_dimension_size(_unvisited_alt_2883, 0)
                __G_T_2861_size_2866 = glam_size(_G_T_2861, 0)
                _frontier_size_2868 = glam_size(frontier, 0)
                _push_pull_cost_2869 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2870 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2871 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _push_pull_condition_2871, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_038627ddfc854aaaa1e98b9c12dbb1ce(_frontier_stored_2862, _G_size_2863, _G_stored_2864, _unvisited_stored_2865, __G_T_2861_size_2866, __G_T_2861_stored_2867, _frontier_size_2868, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _push_pull_cost_2869, _push_pull_cost_2870, _push_pull_condition_2871)
                __G_T_2861_size_2866 = glam_release!(__G_T_2861_size_2866, glam_args)
                _G_size_2863 = glam_release!(_G_size_2863, glam_args)
                _frontier_size_2868 = glam_release!(_frontier_size_2868, glam_args)
                _frontier_stored_2862 = glam_release!(_frontier_stored_2862, glam_args)
                _push_pull_cost_2869 = glam_release!(_push_pull_cost_2869, glam_args)
                _push_pull_cost_2870 = glam_release!(_push_pull_cost_2870, glam_args)
                _unvisited_stored_2865 = glam_release!(_unvisited_stored_2865, glam_args)
                if _push_pull_condition_2871[]
                    _push_pull_condition_2871 = glam_release!(_push_pull_condition_2871, glam_args)
                    ___frontier_2856_alt_2918_size_2984 = glam_size(__frontier_2856_alt_2918, 0)
                    _frontier_stored_2985 = glam_dimension_size(frontier, 0)
                    _G_size_2986 = glam_size(G, 0)
                    __unvisited_alt_2883_stored_2988 = glam_dimension_size(_unvisited_alt_2883, 0)
                    __frontier_2856_est_2989 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2856_use_dense_2983 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2983, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_b3e38c5c8af3442a93c536619464d456(_frontier_stored_2985, _G_size_2986, _G_stored_2987, __unvisited_alt_2883_stored_2988, ___frontier_2856_alt_2918_size_2984, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_est_2989, __frontier_2856_use_dense_2983)
                    ___frontier_2856_alt_2918_size_2984 = glam_release!(___frontier_2856_alt_2918_size_2984, glam_args)
                    __frontier_2856_est_2989 = glam_release!(__frontier_2856_est_2989, glam_args)
                    __unvisited_alt_2883_stored_2988 = glam_release!(__unvisited_alt_2883_stored_2988, glam_args)
                    _G_size_2986 = glam_release!(_G_size_2986, glam_args)
                    _frontier_stored_2985 = glam_release!(_frontier_stored_2985, glam_args)
                    if __frontier_2856_use_dense_2983[]
                        ___frontier_2856_alt_2918_nnz_count_2921 = glam_release!(___frontier_2856_alt_2918_nnz_count_2921, glam_args)
                        __frontier_2856_alt_2918 = glam_release!(__frontier_2856_alt_2918, glam_args)
                        __frontier_2856_alt_2918 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2856_alt_2918_nnz_count_2921 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ___frontier_2856_alt_2918_nnz_count_2921, ) = kernel_04cc8e6c926f496e9b88f41c3ac02126(frontier, G, _unvisited_alt_2883, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_in_dense_2885, level, level_idx, unvisited, __frontier_2856_alt_2918, ___frontier_2856_alt_2918_nnz_count_2921, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_2856_use_dense_2983 = glam_release!(__frontier_2856_use_dense_2983, glam_args)
                        ___frontier_2856_alt_2918_stored_2990 = glam_nnz(__frontier_2856_alt_2918, ___frontier_2856_alt_2918_nnz_count_2921, 0)
                        ___frontier_2856_alt_2918_size_2991 = glam_size(__frontier_2856_alt_2918, 0)
                        __frontier_2856_use_dense_2983 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2856_to_sparse_2992 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_to_sparse_2992, __frontier_2856_use_dense_2983, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_8ca46845b8ec4d0293387de775c9e7b0(___frontier_2856_alt_2918_stored_2990, ___frontier_2856_alt_2918_size_2991, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_use_dense_2983, __frontier_2856_to_sparse_2992)
                        ___frontier_2856_alt_2918_size_2991 = glam_release!(___frontier_2856_alt_2918_size_2991, glam_args)
                        ___frontier_2856_alt_2918_stored_2990 = glam_release!(___frontier_2856_alt_2918_stored_2990, glam_args)
                        if __frontier_2856_to_sparse_2992[]
                            __frontier_2856_to_sparse_2992 = glam_release!(__frontier_2856_to_sparse_2992, glam_args)
                            _frontier_2856 = glam_release!(_frontier_2856, glam_args)
                            _frontier_2856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2856_alt_2918, 0), ))
                            (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2983, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_508e0c3ebdea41b0b37a7ef673b4f113(__frontier_2856_alt_2918, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_use_dense_2983, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _frontier_2856, finch_size(__frontier_2856_alt_2918, 0))
                        else
                            __frontier_2856_to_sparse_2992 = glam_release!(__frontier_2856_to_sparse_2992, glam_args)
                        end
                    else
                        _frontier_2856 = glam_release!(_frontier_2856, glam_args)
                        _frontier_2856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2983, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_dda3c49d16b14302a053140b46bd1077(frontier, G, _unvisited_alt_2883, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2983, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_alt_2872, _unvisited_in_dense_2885, level, level_idx, unvisited, _frontier_2856, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    __frontier_2856_in_dense_2920 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_16b88060a92044da9f2f605b9acb7f2b(__frontier_2856_use_dense_2983, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_in_dense_2920)
                    __frontier_2856_use_dense_2983 = glam_release!(__frontier_2856_use_dense_2983, glam_args)
                else
                    _push_pull_condition_2871 = glam_release!(_push_pull_condition_2871, glam_args)
                    ___frontier_2856_alt_2918_size_2994 = glam_size(__frontier_2856_alt_2918, 0)
                    __G_T_2861_size_2995 = glam_size(_G_T_2861, 0)
                    __unvisited_alt_2883_stored_2996 = glam_dimension_size(_unvisited_alt_2883, 0)
                    _frontier_stored_2997 = glam_dimension_size(frontier, 0)
                    _frontier_size_2999 = glam_size(frontier, 0)
                    __frontier_2856_est_3000 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2856_use_dense_2993 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2993, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_a850f4038c4a42fcb1edf3645299cab9(__G_T_2861_size_2995, __unvisited_alt_2883_stored_2996, _frontier_stored_2997, __G_T_2861_stored_2998, _frontier_size_2999, ___frontier_2856_alt_2918_size_2994, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_est_3000, __frontier_2856_use_dense_2993)
                    ___frontier_2856_alt_2918_size_2994 = glam_release!(___frontier_2856_alt_2918_size_2994, glam_args)
                    __G_T_2861_size_2995 = glam_release!(__G_T_2861_size_2995, glam_args)
                    __frontier_2856_est_3000 = glam_release!(__frontier_2856_est_3000, glam_args)
                    __unvisited_alt_2883_stored_2996 = glam_release!(__unvisited_alt_2883_stored_2996, glam_args)
                    _frontier_size_2999 = glam_release!(_frontier_size_2999, glam_args)
                    _frontier_stored_2997 = glam_release!(_frontier_stored_2997, glam_args)
                    if __frontier_2856_use_dense_2993[]
                        ___frontier_2856_alt_2918_nnz_count_2921 = glam_release!(___frontier_2856_alt_2918_nnz_count_2921, glam_args)
                        __frontier_2856_alt_2918 = glam_release!(__frontier_2856_alt_2918, glam_args)
                        __frontier_2856_alt_2918 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2861, 0), ))
                        ___frontier_2856_alt_2918_nnz_count_2921 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_7355 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ___frontier_2856_alt_2918_nnz_count_2921, ) = kernel_50e436f48d9a4f8db1702e24ec14cbe7(frontier, _G_T_2861, _unvisited_alt_2883, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_in_dense_2885, G, level, level_idx, unvisited, __frontier_2856_alt_2918, ___frontier_2856_alt_2918_nnz_count_2921, _short_circuit_7355, finch_size(frontier, 0), finch_size(_G_T_2861, 0))
                        __frontier_2856_use_dense_2993 = glam_release!(__frontier_2856_use_dense_2993, glam_args)
                        _short_circuit_7355 = glam_release!(_short_circuit_7355, glam_args)
                        ___frontier_2856_alt_2918_stored_3001 = glam_nnz(__frontier_2856_alt_2918, ___frontier_2856_alt_2918_nnz_count_2921, 0)
                        ___frontier_2856_alt_2918_size_3002 = glam_size(__frontier_2856_alt_2918, 0)
                        __frontier_2856_use_dense_2993 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2856_to_sparse_3003 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_to_sparse_3003, __frontier_2856_use_dense_2993, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_8ca46845b8ec4d0293387de775c9e7b0(___frontier_2856_alt_2918_stored_3001, ___frontier_2856_alt_2918_size_3002, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_use_dense_2993, __frontier_2856_to_sparse_3003)
                        ___frontier_2856_alt_2918_size_3002 = glam_release!(___frontier_2856_alt_2918_size_3002, glam_args)
                        ___frontier_2856_alt_2918_stored_3001 = glam_release!(___frontier_2856_alt_2918_stored_3001, glam_args)
                        if __frontier_2856_to_sparse_3003[]
                            __frontier_2856_to_sparse_3003 = glam_release!(__frontier_2856_to_sparse_3003, glam_args)
                            _frontier_2856 = glam_release!(_frontier_2856, glam_args)
                            _frontier_2856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2856_alt_2918, 0), ))
                            (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2993, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_508e0c3ebdea41b0b37a7ef673b4f113(__frontier_2856_alt_2918, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_use_dense_2993, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _frontier_2856, finch_size(__frontier_2856_alt_2918, 0))
                        else
                            __frontier_2856_to_sparse_3003 = glam_release!(__frontier_2856_to_sparse_3003, glam_args)
                        end
                    else
                        _frontier_2856 = glam_release!(_frontier_2856, glam_args)
                        _frontier_2856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2861, 0), ))
                        _short_circuit_7415 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2993, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_e229ee410c4242c18c5b3cb18d63b420(frontier, _G_T_2861, _unvisited_alt_2883, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_use_dense_2993, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_alt_2872, _unvisited_in_dense_2885, G, level, level_idx, unvisited, _frontier_2856, _short_circuit_7415, finch_size(frontier, 0), finch_size(_G_T_2861, 0))
                        _short_circuit_7415 = glam_release!(_short_circuit_7415, glam_args)
                    end
                    __frontier_2856_in_dense_2920 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_16b88060a92044da9f2f605b9acb7f2b(__frontier_2856_use_dense_2993, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_2856_in_dense_2920)
                    __frontier_2856_use_dense_2993 = glam_release!(__frontier_2856_use_dense_2993, glam_args)
                end
            end
        end
        __frontier_alt_2872_size_2877 = glam_size(_frontier_alt_2872, 0)
        if __frontier_2856_in_dense_2920[]
            __frontier_2856_stored_2878 = glam_nnz(__frontier_2856_alt_2918, ___frontier_2856_alt_2918_nnz_count_2921, 0)
            _frontier_est_2879 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_2876 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _frontier_use_dense_2876, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_fe7b01fc4bda4346aec3993b709d9290(__frontier_2856_stored_2878, __frontier_alt_2872_size_2877, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _frontier_est_2879, _frontier_use_dense_2876)
            __frontier_2856_stored_2878 = glam_release!(__frontier_2856_stored_2878, glam_args)
            __frontier_alt_2872_size_2877 = glam_release!(__frontier_alt_2872_size_2877, glam_args)
            _frontier_est_2879 = glam_release!(_frontier_est_2879, glam_args)
            if _frontier_use_dense_2876[]
                __frontier_alt_2872_nnz_count_2875 = glam_release!(__frontier_alt_2872_nnz_count_2875, glam_args)
                _frontier_alt_2872 = glam_release!(_frontier_alt_2872, glam_args)
                _frontier_alt_2872 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_2856_alt_2918, 0), ))
                __frontier_alt_2872_nnz_count_2875 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_alt_2872_nnz_count_2875, ) = kernel_11a642b4c94844fdb7293e5186078370(__frontier_2856_alt_2918, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _frontier_alt_2872, __frontier_alt_2872_nnz_count_2875, finch_size(__frontier_2856_alt_2918, 0))
                _frontier_use_dense_2876 = glam_release!(_frontier_use_dense_2876, glam_args)
                __frontier_alt_2872_stored_2880 = glam_nnz(_frontier_alt_2872, __frontier_alt_2872_nnz_count_2875, 0)
                __frontier_alt_2872_size_2881 = glam_size(_frontier_alt_2872, 0)
                _frontier_use_dense_2876 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_2882 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _frontier_to_sparse_2882, _frontier_use_dense_2876, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_c1163971ea9249a89c12306b988669f8(__frontier_alt_2872_stored_2880, __frontier_alt_2872_size_2881, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _frontier_use_dense_2876, _frontier_to_sparse_2882)
                __frontier_alt_2872_size_2881 = glam_release!(__frontier_alt_2872_size_2881, glam_args)
                __frontier_alt_2872_stored_2880 = glam_release!(__frontier_alt_2872_stored_2880, glam_args)
                if _frontier_to_sparse_2882[]
                    _frontier_to_sparse_2882 = glam_release!(_frontier_to_sparse_2882, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2856_alt_2918, 0), ))
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _frontier_use_dense_2876, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_009ad3e433744431b1cc8b5414f6abe7(__frontier_2856_alt_2918, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _frontier_use_dense_2876, _unvisited_alt_2883, _unvisited_in_dense_2885, G, level, level_idx, unvisited, frontier, finch_size(__frontier_2856_alt_2918, 0))
                else
                    _frontier_to_sparse_2882 = glam_release!(_frontier_to_sparse_2882, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2856_alt_2918, 0), ))
                (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _frontier_use_dense_2876, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_009ad3e433744431b1cc8b5414f6abe7(__frontier_2856_alt_2918, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _frontier_use_dense_2876, _unvisited_alt_2883, _unvisited_in_dense_2885, G, level, level_idx, unvisited, frontier, finch_size(__frontier_2856_alt_2918, 0))
            end
        else
            __frontier_2856_stored_2878 = glam_dimension_size(_frontier_2856, 0)
            _frontier_est_2879 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_2876 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _frontier_use_dense_2876, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_fe7b01fc4bda4346aec3993b709d9290(__frontier_2856_stored_2878, __frontier_alt_2872_size_2877, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _frontier_est_2879, _frontier_use_dense_2876)
            __frontier_2856_stored_2878 = glam_release!(__frontier_2856_stored_2878, glam_args)
            __frontier_alt_2872_size_2877 = glam_release!(__frontier_alt_2872_size_2877, glam_args)
            _frontier_est_2879 = glam_release!(_frontier_est_2879, glam_args)
            if _frontier_use_dense_2876[]
                __frontier_alt_2872_nnz_count_2875 = glam_release!(__frontier_alt_2872_nnz_count_2875, glam_args)
                _frontier_alt_2872 = glam_release!(_frontier_alt_2872, glam_args)
                _frontier_alt_2872 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_2856, 0), ))
                __frontier_alt_2872_nnz_count_2875 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, __frontier_alt_2872_nnz_count_2875, ) = kernel_16270488135241ba95576079e64289a3(_frontier_2856, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _frontier_alt_2872, __frontier_alt_2872_nnz_count_2875, finch_size(_frontier_2856, 0))
                _frontier_use_dense_2876 = glam_release!(_frontier_use_dense_2876, glam_args)
                __frontier_alt_2872_stored_2880 = glam_nnz(_frontier_alt_2872, __frontier_alt_2872_nnz_count_2875, 0)
                __frontier_alt_2872_size_2881 = glam_size(_frontier_alt_2872, 0)
                _frontier_use_dense_2876 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_2882 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _frontier_to_sparse_2882, _frontier_use_dense_2876, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_c1163971ea9249a89c12306b988669f8(__frontier_alt_2872_stored_2880, __frontier_alt_2872_size_2881, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, _frontier_use_dense_2876, _frontier_to_sparse_2882)
                __frontier_alt_2872_size_2881 = glam_release!(__frontier_alt_2872_size_2881, glam_args)
                __frontier_alt_2872_stored_2880 = glam_release!(__frontier_alt_2872_stored_2880, glam_args)
                if _frontier_to_sparse_2882[]
                    _frontier_to_sparse_2882 = glam_release!(_frontier_to_sparse_2882, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_2872, 0), ))
                    (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _frontier_use_dense_2876, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_c84993d7358f4d0d9631bc6a6b37fc51(_frontier_alt_2872, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_use_dense_2876, _unvisited_alt_2883, _unvisited_in_dense_2885, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_2872, 0))
                else
                    _frontier_to_sparse_2882 = glam_release!(_frontier_to_sparse_2882, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_2856, 0), ))
                (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _frontier_use_dense_2876, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_91d95fc42ebb4061a19d7811e0d8c3b1(_frontier_2856, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_alt_2872, _frontier_use_dense_2876, _unvisited_alt_2883, _unvisited_in_dense_2885, G, level, level_idx, unvisited, frontier, finch_size(_frontier_2856, 0))
            end
        end
        _frontier_in_dense_2874 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _frontier_in_dense_2874, _frontier_use_dense_2876, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, ) = kernel_aa61e1c413ee4ada8c3d6637cdfc85e7(_frontier_use_dense_2876, level_idx, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, unvisited, _frontier_in_dense_2874)
        if _frontier_use_dense_2876[]
            _frontier_use_dense_2876 = glam_release!(_frontier_use_dense_2876, glam_args)
            __frontier_alt_2872_stored_3007 = glam_nnz(_frontier_alt_2872, __frontier_alt_2872_nnz_count_2875, 0)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _frontier_in_dense_2874, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_c80aa2146aef492086d095cb565cac86(__frontier_alt_2872_stored_3007, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _frontier_in_dense_2874, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, nonempty)
            __frontier_alt_2872_stored_3007 = glam_release!(__frontier_alt_2872_stored_3007, glam_args)
        else
            _frontier_use_dense_2876 = glam_release!(_frontier_use_dense_2876, glam_args)
            _frontier_stored_3008 = glam_dimension_size(frontier, 0)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _frontier_in_dense_2874, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_c80aa2146aef492086d095cb565cac86(_frontier_stored_3008, __G_T_2861_stored_2867, __G_T_2861_stored_2937, __G_T_2861_stored_2957, __G_T_2861_stored_2977, __G_T_2861_stored_2998, __frontier_2856_alt_2918, __frontier_2856_in_dense_2920, _G_T_2861, _G_stored_2864, _G_stored_2926, _G_stored_2946, _G_stored_2966, _G_stored_2987, _frontier_2856, _frontier_alt_2872, _frontier_in_dense_2874, _unvisited_alt_2883, _unvisited_in_dense_2885, G, frontier, level, level_idx, unvisited, nonempty)
            _frontier_stored_3008 = glam_release!(_frontier_stored_3008, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_2856_alt_2918_nnz_count_2921 = glam_release!(___frontier_2856_alt_2918_nnz_count_2921, glam_args)
    __G_T_2861_stored_2867 = glam_release!(__G_T_2861_stored_2867, glam_args)
    __G_T_2861_stored_2937 = glam_release!(__G_T_2861_stored_2937, glam_args)
    __G_T_2861_stored_2957 = glam_release!(__G_T_2861_stored_2957, glam_args)
    __G_T_2861_stored_2977 = glam_release!(__G_T_2861_stored_2977, glam_args)
    __G_T_2861_stored_2998 = glam_release!(__G_T_2861_stored_2998, glam_args)
    __frontier_2856_alt_2918 = glam_release!(__frontier_2856_alt_2918, glam_args)
    __frontier_alt_2872_nnz_count_2875 = glam_release!(__frontier_alt_2872_nnz_count_2875, glam_args)
    _G_T_2861 = glam_release!(_G_T_2861, glam_args)
    _G_stored_2864 = glam_release!(_G_stored_2864, glam_args)
    _G_stored_2926 = glam_release!(_G_stored_2926, glam_args)
    _G_stored_2946 = glam_release!(_G_stored_2946, glam_args)
    _G_stored_2966 = glam_release!(_G_stored_2966, glam_args)
    _G_stored_2987 = glam_release!(_G_stored_2987, glam_args)
    _frontier_2856 = glam_release!(_frontier_2856, glam_args)
    _frontier_alt_2872 = glam_release!(_frontier_alt_2872, glam_args)
    _unvisited_alt_2883 = glam_release!(_unvisited_alt_2883, glam_args)
    _unvisited_nnz_count_2886 = glam_release!(_unvisited_nnz_count_2886, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_2874[]
        _frontier_in_dense_2874 = glam_release!(_frontier_in_dense_2874, glam_args)
    else
        _frontier_in_dense_2874 = glam_release!(_frontier_in_dense_2874, glam_args)
    end
    _unvisited_in_alt_2917 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_2856_in_dense_2920, _unvisited_in_alt_2917, level, ) = kernel_23b4b295fd394a618c460f36c2d98273(_unvisited_in_dense_2885, __frontier_2856_in_dense_2920, level, _unvisited_in_alt_2917)
    _unvisited_in_dense_2885 = glam_release!(_unvisited_in_dense_2885, glam_args)
    if _unvisited_in_alt_2917[]
        _unvisited_in_alt_2917 = glam_release!(_unvisited_in_alt_2917, glam_args)
    else
        _unvisited_in_alt_2917 = glam_release!(_unvisited_in_alt_2917, glam_args)
    end
    if __frontier_2856_in_dense_2920[]
        __frontier_2856_in_dense_2920 = glam_release!(__frontier_2856_in_dense_2920, glam_args)
    else
        __frontier_2856_in_dense_2920 = glam_release!(__frontier_2856_in_dense_2920, glam_args)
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
