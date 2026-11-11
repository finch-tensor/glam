module Glam_betweenness

using Finch

const GLAM_ARG_NAMES = ("G", "S", )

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#30678 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30679 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#30678, #init_arg#30679, G, S
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_9f4080b5983a4740b33589766add8b80_scalars(v0,v1,v2,v3)
        v2[] := finch_size(v0,0)
        v3[] := finch_size(v1,0)
        return v2,v3,v1,v0
    end
end)

function kernel_9f4080b5983a4740b33589766add8b80(v0, v1, v2, v3)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_results = kernel_9f4080b5983a4740b33589766add8b80_scalars(v0, v1, glam_s_v2, glam_s_v3)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30680 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30681 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30682 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#30680, #init_arg#30681, #init_arg#30682, G, S, paths
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_69aa4fbb6c4843ffb8028a21c07b8a05_scalars(v0,v1,v2,v3,v4,v5)
        v3[] := finch_size(v0,0)
        v4[] := finch_size(v1,0)
        v5[] := finch_size(v0,0)
        return v3,v4,v5,v0,v1,v2
    end
end)

function kernel_69aa4fbb6c4843ffb8028a21c07b8a05(v0, v1, v2, v3, v4, v5)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_results = kernel_69aa4fbb6c4843ffb8028a21c07b8a05_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 2
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30683 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30684 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#30683, #init_arg#30684, G, H, S, paths
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_849104a2e49e4f8f80880de7234b08e9_scalars(v0,v1,v2,v3,v4,v5)
        v4[] := finch_size(v0,0)
        v5[] := finch_size(v1,0)
        return v4,v5,v1,v2,v0,v3
    end
end)

function kernel_849104a2e49e4f8f80880de7234b08e9(v0, v1, v2, v3, v4, v5)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_results = kernel_849104a2e49e4f8f80880de7234b08e9_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 3
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #init_arg#30685 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30686 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#30685, #init_arg#30686, G, H, S, paths, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_94a1f6e1e4e74ac78c6d7dc42c178507_scalars(v0,v1,v2,v3,v4,v5,v6)
        v5[] := finch_size(v0,0)
        v6[] := finch_size(v1,0)
        return v5,v6,v1,v2,v0,v3,v4
    end
end)

function kernel_94a1f6e1e4e74ac78c6d7dc42c178507(v0, v1, v2, v3, v4, v5, v6)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_results = kernel_94a1f6e1e4e74ac78c6d7dc42c178507_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 4
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #init_arg#30687 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30688 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#30687, #init_arg#30688, G, H, S, bc_update, paths, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_709168a86ef441dc9692fad7ab449e59_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v6[] := finch_size(v0,0)
        v7[] := finch_size(v1,0)
        return v6,v7,v1,v2,v0,v3,v4,v5
    end
end)

function kernel_709168a86ef441dc9692fad7ab449e59(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_709168a86ef441dc9692fad7ab449e59_scalars(v0, v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x, glam_results)
end

# block kernel 5
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #init_arg#30689 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30690 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#30689, #init_arg#30690, G, H, S, W, bc_update, paths, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_c1766819b974444ab2619501f70c324d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7[] := finch_size(v0,0)
        v8[] := finch_size(v1,0)
        return v7,v8,v1,v2,v0,v3,v4,v5,v6
    end
end)

function kernel_c1766819b974444ab2619501f70c324d(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_c1766819b974444ab2619501f70c324d_scalars(v0, v1, v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x, glam_results)
end

# block kernel 6
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#30692 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30693 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_count#30730 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#30692, #init_arg#30693, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, #unvisited_nnz_count#30730
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_d6ddb56481d04925ad05c50b0e4eea60_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v18,v19)
        v8 .= 0.0
        for v33 = 1:v14
            for v34 = 1:v15
                let v35 = v0[v34,v33]
                    if !isequal(ifelse(v35,1.0,0.0),0.0)
                        v8[v34,v33] <<Finch.initwrite(0.0)>>= ifelse(v35,1.0,0.0)
                    end
                end
            end
        end
        v1 .= 0.0
        v13 .= 0
        for v36 = 1:v18
            for v37 = 1:v19
                v2[v37,v36] := true
                v13[] += !isequal(true,false)
            end
        end
        v9[] := 0
        v10[] := true
        v11[] := finch_size(v8,0)
        v12[] := finch_size(v8,1)
        return v11,v12,v3,v4,v0,v5,v6,v9,v8,v10,v1,v2,v7,v13
    end
end)

function kernel_d6ddb56481d04925ad05c50b0e4eea60(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v18, v19)
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_d6ddb56481d04925ad05c50b0e4eea60_scalars(v0, v1, v2, v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v18, v19)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x, glam_results)
end

# block kernel 7
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_staged#31054 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: #G_T#30704, #frontier#30673, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_08a8ed969a264e47a47270821b34645d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v37,v38)
        v13 .= false
        for v39 = 1:v14
            for v40 = 1:v15
                let v41 = v0[v40,v39]
                    if !isequal(v41,false)
                        v13[v39,v40] <<Finch.initwrite(false)>>= v41
                    end
                end
            end
        end
        v12 .= false
        for v42 = 1:v37
            for v43 = 1:v38
                let v44 = v13[v43,v42]
                    if !isequal(v44,false)
                        v12[v43,v42] <<Finch.initwrite(false)>>= v44
                    end
                end
            end
        end
        return v12,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_08a8ed969a264e47a47270821b34645d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v37, v38)
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_08a8ed969a264e47a47270821b34645d_scalars(v0, v1, v2, v3, v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, v13, v14, v15, v37, v38)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x, glam_results)
end

# block kernel 8
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30715 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30716 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30704_stored#30710, #G_T#30704, #G_stored#30708, #frontier#30673, #init_arg#30715, #init_arg#30716, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_49b74de776474fde8ca4fb87b80b270a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := finch_size(v0,0)
        v16[] := finch_size(v0,1)
        return v1,v2,v3,v4,v15,v16,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14
    end
end)

function kernel_49b74de776474fde8ca4fb87b80b270a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_49b74de776474fde8ca4fb87b80b270a_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30717 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#30727 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30728 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30704_stored#30710, #G_T#30704, #G_stored#30708, #frontier#30673, #frontier_alt#30714, #frontier_in_dense#30717, #init_arg#30727, #init_arg#30728, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_74ceed1d2cd44e028fab55e849688308_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16[] := false
        v17[] := finch_size(v0,0)
        v18[] := finch_size(v0,1)
        return v1,v2,v3,v4,v5,v16,v17,v18,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15
    end
end)

function kernel_74ceed1d2cd44e028fab55e849688308(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_results = kernel_74ceed1d2cd44e028fab55e849688308_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 10
# arguments: #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30717 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#30759 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30760 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30704_stored#30710, #G_T#30704, #G_stored#30708, #frontier#30673, #frontier_alt#30714, #frontier_in_dense#30717, #init_arg#30759, #init_arg#30760, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_0758bc2e2b6d46dca3b3c7705299bdad_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18[] := true
        v19[] := finch_size(v0,0)
        v20[] := finch_size(v0,1)
        return v1,v2,v3,v0,v4,v5,v19,v20,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_0758bc2e2b6d46dca3b3c7705299bdad(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_0758bc2e2b6d46dca3b3c7705299bdad_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, v10, v11, glam_s_v12, v13, glam_s_v14, v15, v16, v17, glam_s_v18, glam_s_v19, glam_s_v20)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 11
# arguments: ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30717 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #frontier#30673, #frontier_alt#30714, #frontier_in_dense#30717, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_2df2a7a7ceae4b238a1c6eb5bc416165_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20[] := false
        return v0,v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_2df2a7a7ceae4b238a1c6eb5bc416165(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_2df2a7a7ceae4b238a1c6eb5bc416165_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 12
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30717 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #frontier_in_dense#30717, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
    Finch.@finch_kernel function kernel_56ae540cbea44efe9f6eb17903ed535a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v0,v23,v24,v25,v26
    end
end)

function kernel_56ae540cbea44efe9f6eb17903ed535a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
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
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_56ae540cbea44efe9f6eb17903ed535a_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 13
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30695 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_1698b2acb11344c693fe436f9c68a1b8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v30,v31)
        v26[] := (v0[] - 1)
        for v56 = 1:v30
            for v57 = 1:v31
                let v58 = v2[v57,v56]
                    if !isequal((v58 > 0.0),false)
                        v1[v57,v56,identity(v26[] + 1)] <<Finch.initwrite(false)>>= (v58 > 0.0)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v2,v16,v17,v18,v1,v19,v20,v21,v0,v22,v23,v24,v25
    end
end)

function kernel_1698b2acb11344c693fe436f9c68a1b8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v30, v31)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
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
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_1698b2acb11344c693fe436f9c68a1b8_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21, v22, v23, v24, v25, glam_s_v26, v30, v31)
    glam_scalar_store!(v0, glam_s_v0)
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
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 14
# arguments: #unvisited_stored#30732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30733 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30731 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_use_dense#30731, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Scalar{0.0, Float64}(0.0)
        v28 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_161989723c2a4ca79d7fab4655be9f40_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v27[] := min((v0[] * v1[]),(finch_size(v2,0) * finch_size(v2,1)))
        v28[] := (v27[] > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v28,v18,v19,v20,v21,v22,v23,v24,v25,v2,v26
    end
end)

function kernel_161989723c2a4ca79d7fab4655be9f40(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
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
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v27 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v27))
    glam_s_v28 = Finch.Scalar{false, Bool}(glam_scalar_value(v28))
    glam_results = kernel_161989723c2a4ca79d7fab4655be9f40_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, v21, v22, glam_s_v23, v24, v25, v26, glam_s_v27, glam_s_v28)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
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
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v27, glam_s_v27)
    glam_scalar_store!(v28, glam_s_v28)
    return map(x -> x === glam_s_v28 ? v28 : x === glam_s_v27 ? v27 : x === glam_s_v23 ? v23 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 15
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#30730 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#31795 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, #unvisited_nnz_count#30730
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_c9498c3f1a964920be66fc4dd72ead12_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v26 .= 0
        for v56 = 1:v27
            for v57 = 1:v28
                let v58 = v1[v57,v56]
                    v0[v57,v56] += v58
                    v26[] += Finch.and(v2[v57,v56],!(isequal(v58,0.0)))
                end
            end
        end
        v25[] += -(v26[])
        for v59 = 1:v27
            for v60 = 1:v28
                v2[v60,v59] &= isequal(v1[v60,v59],0.0)
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v16,v17,v18,v19,v20,v21,v22,v23,v0,v2,v24,v25
    end
end)

function kernel_c9498c3f1a964920be66fc4dd72ead12(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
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
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_c9498c3f1a964920be66fc4dd72ead12_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, v21, glam_s_v22, v23, v24, glam_s_v25, glam_s_v26, v27, v28)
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
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v25 ? v25 : x === glam_s_v22 ? v22 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 16
# arguments: #unvisited_stored#30735 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30731 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30737 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_to_sparse#30737, #unvisited_use_dense#30731, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Scalar{false, Bool}(false)
        v28 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_255d5699a3c141189fb3e3c50c8f5474_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v27[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v28 .= false
        v28[] <<Finch.initwrite(false)>>= !(v27[])
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v28,v27,v18,v19,v20,v21,v22,v23,v24,v25,v2,v26
    end
end)

function kernel_255d5699a3c141189fb3e3c50c8f5474(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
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
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v27 = Finch.Scalar{false, Bool}(glam_scalar_value(v27))
    glam_s_v28 = Finch.Scalar{false, Bool}(glam_scalar_value(v28))
    glam_results = kernel_255d5699a3c141189fb3e3c50c8f5474_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, v21, v22, glam_s_v23, v24, v25, v26, glam_s_v27, glam_s_v28)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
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
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v27, glam_s_v27)
    glam_scalar_store!(v28, glam_s_v28)
    return map(x -> x === glam_s_v28 ? v28 : x === glam_s_v27 ? v27 : x === glam_s_v23 ? v23 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 17
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30731 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_use_dense#30731, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_f5d998550284411db98faa639bdb92dd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v25 .= false
        for v55 = 1:v26
            for v56 = 1:v27
                let v57 = v0[v56,v55]
                    if !isequal(v57,false)
                        v25[v56,v55] <<Finch.initwrite(false)>>= v57
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v25,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v24
    end
end)

function kernel_f5d998550284411db98faa639bdb92dd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_f5d998550284411db98faa639bdb92dd_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, v20, glam_s_v21, v22, v23, v24, v25, v26, v27)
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
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 18
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30731 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_use_dense#30731, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_92d328e3cb6c4108b90ca2da6b313ae8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v25 .= false
        for v55 = 1:v26
            for v56 = 1:v27
                let v57 = v2[v56,v55]
                    let v58 = v1[v56,v55]
                        v0[v56,v55] += v58
                        if !isequal(Finch.and(v57,isequal(v58,0.0)),false)
                            v25[v56,v55] <<Finch.initwrite(false)>>= Finch.and(v57,isequal(v58,0.0))
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v25,v16,v17,v18,v19,v20,v21,v22,v23,v0,v2,v24
    end
end)

function kernel_92d328e3cb6c4108b90ca2da6b313ae8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_92d328e3cb6c4108b90ca2da6b313ae8_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, v27)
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
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 19
# arguments: ##unvisited_alt#30726_stored#30738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30726_stored#30739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30731 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_use_dense#30731, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_161989723c2a4ca79d7fab4655be9f40

# block kernel 20
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#30730 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, #unvisited_nnz_count#30730
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_211ee0026950431485030e52b2d37233_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v24 .= false
        v25 .= 0
        for v55 = 1:v26
            for v56 = 1:v27
                let v57 = v2[v56,v55]
                    let v58 = v1[v56,v55]
                        v0[v56,v55] += v58
                        v24[v56,v55] <<Finch.initwrite(false)>>= Finch.and(v57,isequal(v58,0.0))
                        v25[] += !isequal(Finch.and(v57,isequal(v58,0.0)),false)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v2,v16,v17,v18,v19,v20,v21,v22,v0,v24,v23,v25
    end
end)

function kernel_211ee0026950431485030e52b2d37233(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_results = kernel_211ee0026950431485030e52b2d37233_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, glam_s_v21, v22, v23, v24, glam_s_v25, v26, v27)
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
    glam_scalar_store!(v25, glam_s_v25)
    return map(x -> x === glam_s_v25 ? v25 : x === glam_s_v21 ? v21 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 21
# arguments: #unvisited_stored#30741 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30731 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30743 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_to_sparse#30743, #unvisited_use_dense#30731, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_255d5699a3c141189fb3e3c50c8f5474

# block kernel 22
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30731 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_use_dense#30731, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_f5d998550284411db98faa639bdb92dd

# block kernel 23
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30731 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_use_dense#30731, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_a37d2a10109344b382f2a9e75a046eb5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        for v55 = 1:v26
            for v56 = 1:v27
                let v57 = v1[v56,v55]
                    v0[v56,v55] += v57
                    v2[v56,v55] &= isequal(v57,0.0)
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v2,v16,v17,v18,v19,v20,v21,v22,v23,v0,v24,v25
    end
end)

function kernel_a37d2a10109344b382f2a9e75a046eb5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_a37d2a10109344b382f2a9e75a046eb5_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, v27)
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
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 24
# arguments: #unvisited_use_dense#30731 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, #unvisited_use_dense#30731, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_00f2736f91444377b36b3f09d8d2019e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_00f2736f91444377b36b3f09d8d2019e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v26 = Finch.Scalar{false, Bool}(glam_scalar_value(v26))
    glam_results = kernel_00f2736f91444377b36b3f09d8d2019e_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17, v18, v19, v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26)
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
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v21 ? v21 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 25
# arguments: #frontier_stored#30705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30707 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30709 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#30711 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30713 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #push_pull_condition#30713, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Scalar{false, Bool}(false)
        v21 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Scalar{0.0, Float64}(0.0)
        v31 = Finch.Scalar{0.0, Float64}(0.0)
        v32 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3e581ff3b7384e35b61ab08f41bd2898_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v30[] := ((max(min(v0[],v1[]),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(v4[],v5[]),1))
        v31[] := ((max(min(v0[],v1[]),1) * max(min(finch_size(v6,0),v5[]),1)) * max(min(min(v2[],v7[]),(finch_size(v8,1) / max(max(v2[],v7[]),1))),1))
        v32[] := (v30[] <= v31[])
        return v7,v9,v10,v11,v12,v13,v6,v4,v14,v15,v16,v17,v18,v8,v32,v19,v20,v3,v21,v22,v23,v24,v25,v26,v27,v28,v29
    end
end)

function kernel_3e581ff3b7384e35b61ab08f41bd2898(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_s_v30 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v30))
    glam_s_v31 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v31))
    glam_s_v32 = Finch.Scalar{false, Bool}(glam_scalar_value(v32))
    glam_results = kernel_3e581ff3b7384e35b61ab08f41bd2898_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23, v24, glam_s_v25, v26, v27, v28, v29, glam_s_v30, glam_s_v31, glam_s_v32)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v30, glam_s_v30)
    glam_scalar_store!(v31, glam_s_v31)
    glam_scalar_store!(v32, glam_s_v32)
    return map(x -> x === glam_s_v32 ? v32 : x === glam_s_v31 ? v31 : x === glam_s_v30 ? v30 : x === glam_s_v25 ? v25 : x === glam_s_v20 ? v20 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 26
# arguments: #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_stored#30764 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_est#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_use_dense#30763 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30763, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Scalar{0.0, Float64}(0.0)
        v29 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ec4dd8448a6840438b3567452c1c6230_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v28[] := min(((max(min(finch_size(v0,0),v1[]),1) * max(min(finch_size(v0,1),finch_size(v2,0)),1)) * max(min(v3[],v4[]),1)),(finch_size(v5,0) * finch_size(v5,1)))
        v29[] := (v28[] > (0.04 * (finch_size(v5,0) * finch_size(v5,1))))
        return v6,v7,v8,v9,v10,v5,v29,v11,v12,v3,v13,v14,v15,v16,v0,v17,v18,v2,v19,v20,v21,v22,v23,v24,v25,v26,v27
    end
end)

function kernel_ec4dd8448a6840438b3567452c1c6230(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v28 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v28))
    glam_s_v29 = Finch.Scalar{false, Bool}(glam_scalar_value(v29))
    glam_results = kernel_ec4dd8448a6840438b3567452c1c6230_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27, glam_s_v28, glam_s_v29)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v28, glam_s_v28)
    glam_scalar_store!(v29, glam_s_v29)
    return map(x -> x === glam_s_v29 ? v29 : x === glam_s_v28 ? v28 : x === glam_s_v23 ? v23 : x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 27
# arguments: #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30673_alt#30758_nnz_count#30762 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ###frontier#30673_alt#30758_nnz_count#30762
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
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
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_cc389088614c43bcad3bf6b0b5f0f285_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
        v25 .= 0.0
        for v56 = 1:v27
            for v57 = 1:v28
                let v58 = v0[v57,v56]
                    if !isequal(v58,0.0)
                        for v59 = 1:v30
                            v25[v59,v56] += ((v58 * v1[v59,v57]) * v2[v59,v56])
                        end
                    end
                end
            end
        end
        v26 .= 0
        for v60 = 1:v27
            for v61 = 1:v30
                v26[] += !isequal(v25[v61,v60],0.0)
            end
        end
        return v3,v4,v5,v6,v7,v25,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v1,v17,v18,v19,v20,v21,v22,v23,v2,v24,v26
    end
end)

function kernel_cc389088614c43bcad3bf6b0b5f0f285(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_cc389088614c43bcad3bf6b0b5f0f285_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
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
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v21 ? v21 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 28
# arguments: ###frontier#30673_alt#30758_stored#30768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30673_alt#30758_stored#30769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_use_dense#30763 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30673_to_sparse#30770 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_to_sparse#30770, ##frontier#30673_use_dense#30763, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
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
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Scalar{false, Bool}(false)
        v29 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_94a3d40561ef4529af8cffac2db8b9a6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v28[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v29 .= false
        v29[] <<Finch.initwrite(false)>>= !(v28[])
        return v3,v4,v5,v6,v7,v2,v29,v28,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27
    end
end)

function kernel_94a3d40561ef4529af8cffac2db8b9a6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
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
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v28 = Finch.Scalar{false, Bool}(glam_scalar_value(v28))
    glam_s_v29 = Finch.Scalar{false, Bool}(glam_scalar_value(v29))
    glam_results = kernel_94a3d40561ef4529af8cffac2db8b9a6_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27, glam_s_v28, glam_s_v29)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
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
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v28, glam_s_v28)
    glam_scalar_store!(v29, glam_s_v29)
    return map(x -> x === glam_s_v29 ? v29 : x === glam_s_v28 ? v28 : x === glam_s_v23 ? v23 : x === glam_s_v17 ? v17 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 29
# arguments: ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_use_dense#30763 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30763, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_77c30841030e4c01b5e792597e6d10c3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v26 .= 0.0
        for v56 = 1:v27
            for v57 = 1:v28
                let v58 = v0[v57,v56]
                    if !isequal(v58,0.0)
                        v26[v57,v56] <<Finch.initwrite(0.0)>>= v58
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v26,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_77c30841030e4c01b5e792597e6d10c3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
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
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_77c30841030e4c01b5e792597e6d10c3_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, v20, glam_s_v21, v22, v23, v24, v25, v26, v27, v28)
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
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 30
# arguments: #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_use_dense#30763 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30763, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_b6cd1e5fe45f4ee6b4ef99a13553c503_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
        v26 .= 0.0
        for v56 = 1:v27
            for v57 = 1:v28
                let v58 = v0[v57,v56]
                    if !isequal(v58,0.0)
                        for v59 = 1:v30
                            let v60 = v2[v59,v56]
                                let v61 = v1[v59,v57]
                                    if !isequal(((v58 * v61) * v60),0.0)
                                        v26[v59,v56] += ((v58 * v61) * v60)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v0,v16,v17,v1,v18,v19,v20,v21,v22,v23,v24,v2,v25
    end
end)

function kernel_b6cd1e5fe45f4ee6b4ef99a13553c503(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_b6cd1e5fe45f4ee6b4ef99a13553c503_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 31
# arguments: ##frontier#30673_use_dense#30763 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_dc99c14f8b7e40b4ad9b50b9e6259771_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v27 .= false
        v27[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v27,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26
    end
end)

function kernel_dc99c14f8b7e40b4ad9b50b9e6259771(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v27 = Finch.Scalar{false, Bool}(glam_scalar_value(v27))
    glam_results = kernel_dc99c14f8b7e40b4ad9b50b9e6259771_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27)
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
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v27, glam_s_v27)
    return map(x -> x === glam_s_v27 ? v27 : x === glam_s_v22 ? v22 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 32
# arguments: #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_stored#30772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_stored#30773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_est#30775 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_use_dense#30771 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30771, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Scalar{0.0, Float64}(0.0)
        v29 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_8b56dc1d09b244d7b5aad61465d02c7e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v28[] := min(((max(min(finch_size(v0,0),v1[]),1) * max(min(finch_size(v2,0),v3[]),1)) * max(min(min(finch_size(v0,1),v4[]),(finch_size(v0,1) / max(max(finch_size(v0,1),v4[]),1))),1)),(finch_size(v5,0) * finch_size(v5,1)))
        v29[] := (v28[] > (0.04 * (finch_size(v5,0) * finch_size(v5,1))))
        return v6,v4,v7,v8,v9,v5,v29,v2,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27
    end
end)

function kernel_8b56dc1d09b244d7b5aad61465d02c7e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v28 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v28))
    glam_s_v29 = Finch.Scalar{false, Bool}(glam_scalar_value(v29))
    glam_results = kernel_8b56dc1d09b244d7b5aad61465d02c7e_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27, glam_s_v28, glam_s_v29)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v28, glam_s_v28)
    glam_scalar_store!(v29, glam_s_v29)
    return map(x -> x === glam_s_v29 ? v29 : x === glam_s_v28 ? v28 : x === glam_s_v23 ? v23 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 33
# arguments: #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30673_alt#30758_nnz_count#30762 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#33273 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ###frontier#30673_alt#30758_nnz_count#30762
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_d241a79e392848c6a5cbaa054edc9276_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v25 .= 0.0
        v26 .= 0
        for v57 = 1:v28
            for v58 = 1:v30
                let v59 = v2[v58,v57]
                    if !isequal(v59,false)
                        v27 .= 0.0
                        for v60 = 1:v29
                            v27[] += ((v0[v60,v57] * v1[v60,v58]) * v59)
                        end
                        v25[v58,v57] += v27[]
                        v26[] += !isequal(v27[],0.0)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v25,v1,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v2,v24,v26
    end
end)

function kernel_d241a79e392848c6a5cbaa054edc9276(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_d241a79e392848c6a5cbaa054edc9276_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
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
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v21 ? v21 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 34
# arguments: ###frontier#30673_alt#30758_stored#30776 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30673_alt#30758_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_use_dense#30771 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30673_to_sparse#30778 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_to_sparse#30778, ##frontier#30673_use_dense#30771, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_94a3d40561ef4529af8cffac2db8b9a6

# block kernel 35
# arguments: ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_use_dense#30771 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30771, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_77c30841030e4c01b5e792597e6d10c3

# block kernel 36
# arguments: #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_use_dense#30771 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#33362 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30771, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_619acaa76cf14b60a2bd7dd00f252d3c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v26 .= 0.0
        for v57 = 1:v28
            for v58 = 1:v30
                let v59 = v2[v58,v57]
                    if !isequal(v59,false)
                        v27 .= 0.0
                        for v60 = 1:v29
                            v27[] += ((v0[v60,v57] * v1[v60,v58]) * v59)
                        end
                        if !isequal(v27[],0.0)
                            v26[v58,v57] += v27[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v26,v0,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v2,v25
    end
end)

function kernel_619acaa76cf14b60a2bd7dd00f252d3c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_619acaa76cf14b60a2bd7dd00f252d3c_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 37
# arguments: ##frontier#30673_use_dense#30771 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_dc99c14f8b7e40b4ad9b50b9e6259771

# block kernel 38
# arguments: #frontier_stored#30705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30707 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30709 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#30711 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30713 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #push_pull_condition#30713, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_3e581ff3b7384e35b61ab08f41bd2898

# block kernel 39
# arguments: #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30726_stored#30781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_est#30782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_use_dense#30779 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30779, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Scalar{0.0, Float64}(0.0)
        v28 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_647d755c4e774449abbe51345dd8419d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v27[] := min(((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v0,1),finch_size(v2,0)),1)) * max(min(v3[],v4[]),1)),(finch_size(v5,0) * finch_size(v5,1)))
        v28[] := (v27[] > (0.04 * (finch_size(v5,0) * finch_size(v5,1))))
        return v6,v7,v8,v9,v10,v5,v28,v11,v12,v13,v3,v14,v15,v16,v0,v1,v17,v2,v18,v19,v20,v21,v22,v23,v24,v25,v26
    end
end)

function kernel_647d755c4e774449abbe51345dd8419d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v27 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v27))
    glam_s_v28 = Finch.Scalar{false, Bool}(glam_scalar_value(v28))
    glam_results = kernel_647d755c4e774449abbe51345dd8419d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, glam_s_v28)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v27, glam_s_v27)
    glam_scalar_store!(v28, glam_s_v28)
    return map(x -> x === glam_s_v28 ? v28 : x === glam_s_v27 ? v27 : x === glam_s_v22 ? v22 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 40
# arguments: #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30673_alt#30758_nnz_count#30762 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ###frontier#30673_alt#30758_nnz_count#30762
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_7f8d875e7df04965868354b9df55084b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
        v25 .= 0.0
        for v56 = 1:v27
            for v57 = 1:v28
                let v58 = v0[v57,v56]
                    if !isequal(v58,0.0)
                        for v59 = 1:v30
                            v25[v59,v56] += ((v58 * v1[v59,v57]) * v2[Finch.follow(v59),v56])
                        end
                    end
                end
            end
        end
        v26 .= 0
        for v60 = 1:v27
            for v61 = 1:v30
                v26[] += !isequal(v25[v61,v60],0.0)
            end
        end
        return v3,v4,v5,v6,v7,v25,v8,v9,v10,v11,v12,v13,v14,v0,v2,v15,v1,v16,v17,v18,v19,v20,v21,v22,v23,v24,v26
    end
end)

function kernel_7f8d875e7df04965868354b9df55084b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_7f8d875e7df04965868354b9df55084b_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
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
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 41
# arguments: ###frontier#30673_alt#30758_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30673_alt#30758_stored#30784 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_use_dense#30779 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30673_to_sparse#30785 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_to_sparse#30785, ##frontier#30673_use_dense#30779, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_94a3d40561ef4529af8cffac2db8b9a6

# block kernel 42
# arguments: ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_use_dense#30779 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30779, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_77c30841030e4c01b5e792597e6d10c3

# block kernel 43
# arguments: #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_use_dense#30779 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30779, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_844b00075bae4ca69cdd9bab1c1d4585_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
        v26 .= 0.0
        for v56 = 1:v27
            for v57 = 1:v28
                let v58 = v0[v57,v56]
                    if !isequal(v58,0.0)
                        for v59 = 1:v30
                            let v60 = v2[Finch.follow(v59),v56]
                                let v61 = v1[v59,v57]
                                    if !isequal(((v58 * v61) * v60),0.0)
                                        v26[v59,v56] += ((v58 * v61) * v60)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v0,v2,v16,v1,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_844b00075bae4ca69cdd9bab1c1d4585(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_844b00075bae4ca69cdd9bab1c1d4585_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 44
# arguments: ##frontier#30673_use_dense#30779 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_dc99c14f8b7e40b4ad9b50b9e6259771

# block kernel 45
# arguments: #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#30726_stored#30787 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_est#30789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_use_dense#30786 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30786, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Scalar{0.0, Float64}(0.0)
        v28 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_52abda70246b49b9930920357224e6e2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v27[] := min(((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1)) * max(min(min(finch_size(v0,1),v4[]),(finch_size(v0,1) / max(max(finch_size(v0,1),v4[]),1))),1)),(finch_size(v5,0) * finch_size(v5,1)))
        v28[] := (v27[] > (0.04 * (finch_size(v5,0) * finch_size(v5,1))))
        return v6,v7,v4,v8,v9,v5,v28,v2,v10,v11,v12,v13,v14,v15,v0,v1,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26
    end
end)

function kernel_52abda70246b49b9930920357224e6e2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v27 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v27))
    glam_s_v28 = Finch.Scalar{false, Bool}(glam_scalar_value(v28))
    glam_results = kernel_52abda70246b49b9930920357224e6e2_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, glam_s_v28)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v27, glam_s_v27)
    glam_scalar_store!(v28, glam_s_v28)
    return map(x -> x === glam_s_v28 ? v28 : x === glam_s_v27 ? v27 : x === glam_s_v22 ? v22 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 46
# arguments: #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30673_alt#30758_nnz_count#30762 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#34412 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ###frontier#30673_alt#30758_nnz_count#30762
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_16df31db0a6e4647b6a7efe57176537d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v25 .= 0.0
        v26 .= 0
        for v57 = 1:v28
            for v58 = 1:v30
                let v59 = v2[v58,v57]
                    if !isequal(v59,false)
                        v27 .= 0.0
                        for v60 = 1:v29
                            v27[] += ((v0[v60,v57] * v1[v60,v58]) * v59)
                        end
                        v25[v58,v57] += v27[]
                        v26[] += !isequal(v27[],0.0)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v25,v1,v8,v9,v10,v11,v12,v13,v0,v2,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v26
    end
end)

function kernel_16df31db0a6e4647b6a7efe57176537d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_16df31db0a6e4647b6a7efe57176537d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, v15, v16, v17, v18, v19, glam_s_v20, v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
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
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v20 ? v20 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 47
# arguments: ###frontier#30673_alt#30758_stored#30790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30673_alt#30758_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_use_dense#30786 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30673_to_sparse#30792 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_to_sparse#30792, ##frontier#30673_use_dense#30786, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_94a3d40561ef4529af8cffac2db8b9a6

# block kernel 48
# arguments: ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_use_dense#30786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30786, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_77c30841030e4c01b5e792597e6d10c3

# block kernel 49
# arguments: #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_use_dense#30786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#34501 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30786, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_56d52dbb06874fad898676f1225f7c8f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v26 .= 0.0
        for v57 = 1:v28
            for v58 = 1:v30
                let v59 = v2[v58,v57]
                    if !isequal(v59,false)
                        v27 .= 0.0
                        for v60 = 1:v29
                            v27[] += ((v0[v60,v57] * v1[v60,v58]) * v59)
                        end
                        if !isequal(v27[],0.0)
                            v26[v58,v57] += v27[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v26,v0,v2,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_56d52dbb06874fad898676f1225f7c8f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_56d52dbb06874fad898676f1225f7c8f_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, v20, glam_s_v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 50
# arguments: ##frontier#30673_use_dense#30786 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_dc99c14f8b7e40b4ad9b50b9e6259771

# block kernel 51
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30695 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_8567a8f1aa8c435e87f352a889ee3071_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v30,v31)
        v26[] := (v0[] - 1)
        for v56 = 1:v30
            for v57 = 1:v31
                let v58 = v2[v57,v56]
                    if !isequal((v58 > 0.0),false)
                        v1[v57,v56,identity(v26[] + 1)] <<Finch.initwrite(false)>>= (v58 > 0.0)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v1,v20,v21,v22,v0,v2,v23,v24,v25
    end
end)

function kernel_8567a8f1aa8c435e87f352a889ee3071(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v30, v31)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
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
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_8567a8f1aa8c435e87f352a889ee3071_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, v21, v22, v23, v24, v25, glam_s_v26, v30, v31)
    glam_scalar_store!(v0, glam_s_v0)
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
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 52
# arguments: #unvisited_stored#30745 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30744 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_use_dense#30744, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_161989723c2a4ca79d7fab4655be9f40

# block kernel 53
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#30730 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#35019 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, #unvisited_nnz_count#30730
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_3827990e096947c3abb3d9291540caae_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v26 .= 0
        for v56 = 1:v27
            for v57 = 1:v28
                let v58 = v1[v57,v56]
                    v0[v57,v56] += v58
                    v26[] += Finch.and(v2[v57,v56],!(isequal(v58,0.0)))
                end
            end
        end
        v25[] += -(v26[])
        for v59 = 1:v27
            for v60 = 1:v28
                v2[v60,v59] &= isequal(v1[v60,v59],0.0)
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v1,v0,v2,v24,v25
    end
end)

function kernel_3827990e096947c3abb3d9291540caae(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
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
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_3827990e096947c3abb3d9291540caae_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26, v27, v28)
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
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v25 ? v25 : x === glam_s_v23 ? v23 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 54
# arguments: #unvisited_stored#30748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30744 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30750 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_to_sparse#30750, #unvisited_use_dense#30744, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_255d5699a3c141189fb3e3c50c8f5474

# block kernel 55
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30744 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_use_dense#30744, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_f5d998550284411db98faa639bdb92dd

# block kernel 56
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30744 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_use_dense#30744, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_d519ffaf1cd047d8acdc6e1c1e15e469_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v25 .= false
        for v55 = 1:v26
            for v56 = 1:v27
                let v57 = v2[v56,v55]
                    let v58 = v1[v56,v55]
                        v0[v56,v55] += v58
                        if !isequal(Finch.and(v57,isequal(v58,0.0)),false)
                            v25[v56,v55] <<Finch.initwrite(false)>>= Finch.and(v57,isequal(v58,0.0))
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v25,v17,v18,v19,v20,v21,v22,v23,v1,v0,v2,v24
    end
end)

function kernel_d519ffaf1cd047d8acdc6e1c1e15e469(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_d519ffaf1cd047d8acdc6e1c1e15e469_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27)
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
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 57
# arguments: ##unvisited_alt#30726_stored#30751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30726_stored#30752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30744 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_use_dense#30744, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_161989723c2a4ca79d7fab4655be9f40

# block kernel 58
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#30730 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, #unvisited_nnz_count#30730
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_d896fff1b69641149e2df218bca69ddf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v24 .= false
        v25 .= 0
        for v55 = 1:v26
            for v56 = 1:v27
                let v57 = v2[v56,v55]
                    let v58 = v1[v56,v55]
                        v0[v56,v55] += v58
                        v24[v56,v55] <<Finch.initwrite(false)>>= Finch.and(v57,isequal(v58,0.0))
                        v25[] += !isequal(Finch.and(v57,isequal(v58,0.0)),false)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v2,v17,v18,v19,v20,v21,v22,v1,v0,v24,v23,v25
    end
end)

function kernel_d896fff1b69641149e2df218bca69ddf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_results = kernel_d896fff1b69641149e2df218bca69ddf_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, v21, glam_s_v22, v23, v24, glam_s_v25, v26, v27)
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
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v25, glam_s_v25)
    return map(x -> x === glam_s_v25 ? v25 : x === glam_s_v22 ? v22 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 59
# arguments: #unvisited_stored#30754 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30755 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30744 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30756 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_to_sparse#30756, #unvisited_use_dense#30744, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_255d5699a3c141189fb3e3c50c8f5474

# block kernel 60
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30744 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_use_dense#30744, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_f5d998550284411db98faa639bdb92dd

# block kernel 61
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30744 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_use_dense#30744, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_a8a1d4b51f834ea8b18e3b694236edcd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        for v55 = 1:v26
            for v56 = 1:v27
                let v57 = v1[v56,v55]
                    v0[v56,v55] += v57
                    v2[v56,v55] &= isequal(v57,0.0)
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v2,v17,v18,v19,v20,v21,v22,v23,v1,v0,v24,v25
    end
end)

function kernel_a8a1d4b51f834ea8b18e3b694236edcd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_a8a1d4b51f834ea8b18e3b694236edcd_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27)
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
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 62
# arguments: #unvisited_use_dense#30744 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, #unvisited_use_dense#30744, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_00f2736f91444377b36b3f09d8d2019e

# block kernel 63
# arguments: #frontier_stored#30705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30707 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30709 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#30711 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30713 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #push_pull_condition#30713, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Scalar{false, Bool}(false)
        v22 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Scalar{0.0, Float64}(0.0)
        v31 = Finch.Scalar{0.0, Float64}(0.0)
        v32 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_47b40bb11f34474e87d5ecc4818a3701_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v30[] := ((max(min(v0[],v1[]),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(v4[],v5[]),1))
        v31[] := ((max(min(v0[],v1[]),1) * max(min(finch_size(v6,0),v5[]),1)) * max(min(min(v2[],v7[]),(finch_size(v8,1) / max(max(v2[],v7[]),1))),1))
        v32[] := (v30[] <= v31[])
        return v7,v9,v10,v11,v12,v13,v6,v4,v14,v15,v16,v17,v18,v19,v32,v20,v21,v3,v22,v23,v24,v25,v26,v8,v27,v28,v29
    end
end)

function kernel_47b40bb11f34474e87d5ecc4818a3701(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_s_v30 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v30))
    glam_s_v31 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v31))
    glam_s_v32 = Finch.Scalar{false, Bool}(glam_scalar_value(v32))
    glam_results = kernel_47b40bb11f34474e87d5ecc4818a3701_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v29, glam_s_v30, glam_s_v31, glam_s_v32)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v26, glam_s_v26)
    glam_scalar_store!(v30, glam_s_v30)
    glam_scalar_store!(v31, glam_s_v31)
    glam_scalar_store!(v32, glam_s_v32)
    return map(x -> x === glam_s_v32 ? v32 : x === glam_s_v31 ? v31 : x === glam_s_v30 ? v30 : x === glam_s_v26 ? v26 : x === glam_s_v21 ? v21 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 64
# arguments: #frontier_stored#30794 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30798 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_est#30799 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_use_dense#30793 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30793, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Scalar{false, Bool}(false)
        v21 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Scalar{0.0, Float64}(0.0)
        v31 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c216c0c803aa4cb1a77bee15b06f1db0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v30[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(v4[],v5[]),1)),(finch_size(v6,0) * finch_size(v6,1)))
        v31[] := (v30[] > (0.04 * (finch_size(v6,0) * finch_size(v6,1))))
        return v7,v8,v9,v10,v11,v6,v31,v12,v13,v14,v15,v4,v16,v17,v18,v19,v20,v3,v21,v22,v23,v24,v25,v26,v27,v28,v29
    end
end)

function kernel_c216c0c803aa4cb1a77bee15b06f1db0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_s_v30 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v30))
    glam_s_v31 = Finch.Scalar{false, Bool}(glam_scalar_value(v31))
    glam_results = kernel_c216c0c803aa4cb1a77bee15b06f1db0_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, v24, glam_s_v25, v26, v27, v28, v29, glam_s_v30, glam_s_v31)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v30, glam_s_v30)
    glam_scalar_store!(v31, glam_s_v31)
    return map(x -> x === glam_s_v31 ? v31 : x === glam_s_v30 ? v30 : x === glam_s_v25 ? v25 : x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 65
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30673_alt#30758_nnz_count#30762 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ###frontier#30673_alt#30758_nnz_count#30762
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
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
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_3797472c943148be8220592ec14e0969_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
        v25 .= 0.0
        for v56 = 1:v27
            for v57 = 1:v28
                let v58 = v0[v57,v56]
                    if !isequal(v58,0.0)
                        for v59 = 1:v30
                            v25[v59,v56] += ((v58 * v1[v59,v57]) * v2[v59,v56])
                        end
                    end
                end
            end
        end
        v26 .= 0
        for v60 = 1:v27
            for v61 = 1:v30
                v26[] += !isequal(v25[v61,v60],0.0)
            end
        end
        return v3,v4,v5,v6,v7,v25,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v1,v18,v19,v20,v21,v22,v0,v23,v2,v24,v26
    end
end)

function kernel_3797472c943148be8220592ec14e0969(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_3797472c943148be8220592ec14e0969_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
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
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v22 ? v22 : x === glam_s_v17 ? v17 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 66
# arguments: ###frontier#30673_alt#30758_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30673_alt#30758_stored#30801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_use_dense#30793 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30673_to_sparse#30802 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_to_sparse#30802, ##frontier#30673_use_dense#30793, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_94a3d40561ef4529af8cffac2db8b9a6

# block kernel 67
# arguments: ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_use_dense#30793 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30793, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_77c30841030e4c01b5e792597e6d10c3

# block kernel 68
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_use_dense#30793 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30793, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_8763a4df3a4c4e35b6d98fe130bdbd1a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
        v26 .= 0.0
        for v56 = 1:v27
            for v57 = 1:v28
                let v58 = v0[v57,v56]
                    if !isequal(v58,0.0)
                        for v59 = 1:v30
                            let v60 = v2[v59,v56]
                                let v61 = v1[v59,v57]
                                    if !isequal(((v58 * v61) * v60),0.0)
                                        v26[v59,v56] += ((v58 * v61) * v60)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v16,v17,v18,v1,v19,v20,v21,v22,v23,v0,v24,v2,v25
    end
end)

function kernel_8763a4df3a4c4e35b6d98fe130bdbd1a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_8763a4df3a4c4e35b6d98fe130bdbd1a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27, v28, v30)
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
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 69
# arguments: ##frontier#30673_use_dense#30793 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_dc99c14f8b7e40b4ad9b50b9e6259771

# block kernel 70
# arguments: #frontier_stored#30804 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30805 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_stored#30806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_est#30809 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_use_dense#30803 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30803, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Scalar{false, Bool}(false)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Scalar{0.0, Float64}(0.0)
        v31 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_16d5f851900b443fa613a31fb889b0cf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v30[] := min(((max(min(v0[],v1[]),1) * max(min(finch_size(v2,0),v3[]),1)) * max(min(min(v4[],v5[]),(finch_size(v6,1) / max(max(v4[],v5[]),1))),1)),(finch_size(v7,0) * finch_size(v7,1)))
        v31[] := (v30[] > (0.04 * (finch_size(v7,0) * finch_size(v7,1))))
        return v8,v9,v10,v5,v11,v7,v31,v2,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v6,v27,v28,v29
    end
end)

function kernel_16d5f851900b443fa613a31fb889b0cf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_s_v30 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v30))
    glam_s_v31 = Finch.Scalar{false, Bool}(glam_scalar_value(v31))
    glam_results = kernel_16d5f851900b443fa613a31fb889b0cf_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v29, glam_s_v30, glam_s_v31)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v26, glam_s_v26)
    glam_scalar_store!(v30, glam_s_v30)
    glam_scalar_store!(v31, glam_s_v31)
    return map(x -> x === glam_s_v31 ? v31 : x === glam_s_v30 ? v30 : x === glam_s_v26 ? v26 : x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 71
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30673_alt#30758_nnz_count#30762 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#36505 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ###frontier#30673_alt#30758_nnz_count#30762
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_2df786dfabfe4c75817ffb09b084f6da_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v25 .= 0.0
        v26 .= 0
        for v57 = 1:v28
            for v58 = 1:v30
                let v59 = v2[v58,v57]
                    if !isequal(v59,false)
                        v27 .= 0.0
                        for v60 = 1:v29
                            v27[] += ((v0[Finch.follow(v60),v57] * v1[v60,v58]) * v59)
                        end
                        v25[v58,v57] += v27[]
                        v26[] += !isequal(v27[],0.0)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v25,v1,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v0,v23,v2,v24,v26
    end
end)

function kernel_2df786dfabfe4c75817ffb09b084f6da(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_2df786dfabfe4c75817ffb09b084f6da_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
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
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v22 ? v22 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 72
# arguments: ###frontier#30673_alt#30758_stored#30810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30673_alt#30758_stored#30811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_use_dense#30803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30673_to_sparse#30812 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_to_sparse#30812, ##frontier#30673_use_dense#30803, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_94a3d40561ef4529af8cffac2db8b9a6

# block kernel 73
# arguments: ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_use_dense#30803 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30803, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_77c30841030e4c01b5e792597e6d10c3

# block kernel 74
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_use_dense#30803 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#36594 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30803, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_96a7c959f4224ce3845bc1931d385465_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v26 .= 0.0
        for v57 = 1:v28
            for v58 = 1:v30
                let v59 = v2[v58,v57]
                    if !isequal(v59,false)
                        v27 .= 0.0
                        for v60 = 1:v29
                            v27[] += ((v0[Finch.follow(v60),v57] * v1[v60,v58]) * v59)
                        end
                        if !isequal(v27[],0.0)
                            v26[v58,v57] += v27[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v26,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v24,v2,v25
    end
end)

function kernel_96a7c959f4224ce3845bc1931d385465(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_96a7c959f4224ce3845bc1931d385465_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 75
# arguments: ##frontier#30673_use_dense#30803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_dc99c14f8b7e40b4ad9b50b9e6259771

# block kernel 76
# arguments: #frontier_stored#30705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30707 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30709 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#30711 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30713 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #push_pull_condition#30713, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_47b40bb11f34474e87d5ecc4818a3701

# block kernel 77
# arguments: #frontier_stored#30814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#30815 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30726_stored#30817 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_est#30818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_use_dense#30813 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30813, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Scalar{0.0, Float64}(0.0)
        v30 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_27ba21a9d2784b1d8700721e6fa35275_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min(((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(v4[],v5[]),1)),(finch_size(v6,0) * finch_size(v6,1)))
        v30[] := (v29[] > (0.04 * (finch_size(v6,0) * finch_size(v6,1))))
        return v7,v8,v9,v10,v11,v6,v30,v12,v13,v14,v15,v16,v4,v17,v18,v1,v19,v3,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

function kernel_27ba21a9d2784b1d8700721e6fa35275(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_s_v24 = Finch.Scalar{0, Int64}(glam_scalar_value(v24))
    glam_s_v29 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v29))
    glam_s_v30 = Finch.Scalar{false, Bool}(glam_scalar_value(v30))
    glam_results = kernel_27ba21a9d2784b1d8700721e6fa35275_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, v20, v21, v22, v23, glam_s_v24, v25, v26, v27, v28, glam_s_v29, glam_s_v30)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v24, glam_s_v24)
    glam_scalar_store!(v29, glam_s_v29)
    glam_scalar_store!(v30, glam_s_v30)
    return map(x -> x === glam_s_v30 ? v30 : x === glam_s_v29 ? v29 : x === glam_s_v24 ? v24 : x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 78
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30673_alt#30758_nnz_count#30762 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ###frontier#30673_alt#30758_nnz_count#30762
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_31c8c454db22493e80dfb4c5f118d3ee_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
        v25 .= 0.0
        for v56 = 1:v27
            for v57 = 1:v28
                let v58 = v0[v57,v56]
                    if !isequal(v58,0.0)
                        for v59 = 1:v30
                            v25[v59,v56] += ((v58 * v1[v59,v57]) * v2[Finch.follow(v59),v56])
                        end
                    end
                end
            end
        end
        v26 .= 0
        for v60 = 1:v27
            for v61 = 1:v30
                v26[] += !isequal(v25[v61,v60],0.0)
            end
        end
        return v3,v4,v5,v6,v7,v25,v8,v9,v10,v11,v12,v13,v14,v15,v2,v16,v1,v17,v18,v19,v20,v21,v0,v22,v23,v24,v26
    end
end)

function kernel_31c8c454db22493e80dfb4c5f118d3ee(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_31c8c454db22493e80dfb4c5f118d3ee_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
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
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v21 ? v21 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 79
# arguments: ###frontier#30673_alt#30758_stored#30819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30673_alt#30758_stored#30820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_use_dense#30813 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30673_to_sparse#30821 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_to_sparse#30821, ##frontier#30673_use_dense#30813, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_94a3d40561ef4529af8cffac2db8b9a6

# block kernel 80
# arguments: ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_use_dense#30813 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30813, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_77c30841030e4c01b5e792597e6d10c3

# block kernel 81
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_use_dense#30813 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30813, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_dc64c781fdfd4b71a48adb6e62aef1c4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
        v26 .= 0.0
        for v56 = 1:v27
            for v57 = 1:v28
                let v58 = v0[v57,v56]
                    if !isequal(v58,0.0)
                        for v59 = 1:v30
                            let v60 = v2[Finch.follow(v59),v56]
                                let v61 = v1[v59,v57]
                                    if !isequal(((v58 * v61) * v60),0.0)
                                        v26[v59,v56] += ((v58 * v61) * v60)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v16,v2,v17,v1,v18,v19,v20,v21,v22,v0,v23,v24,v25
    end
end)

function kernel_dc64c781fdfd4b71a48adb6e62aef1c4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_dc64c781fdfd4b71a48adb6e62aef1c4_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 82
# arguments: ##frontier#30673_use_dense#30813 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_dc99c14f8b7e40b4ad9b50b9e6259771

# block kernel 83
# arguments: #frontier_stored#30823 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#30726_stored#30824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_est#30827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_use_dense#30822 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30822, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Scalar{0.0, Float64}(0.0)
        v30 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_682e6182cb15474fbd7eefb9fe8a8493_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min(((max(min(v0[],finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1)) * max(min(min(v4[],v5[]),(finch_size(v6,1) / max(max(v4[],v5[]),1))),1)),(finch_size(v7,0) * finch_size(v7,1)))
        v30[] := (v29[] > (0.04 * (finch_size(v7,0) * finch_size(v7,1))))
        return v8,v9,v10,v11,v5,v7,v30,v2,v12,v13,v14,v15,v16,v17,v18,v1,v19,v20,v21,v22,v23,v24,v25,v6,v26,v27,v28
    end
end)

function kernel_682e6182cb15474fbd7eefb9fe8a8493(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_s_v29 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v29))
    glam_s_v30 = Finch.Scalar{false, Bool}(glam_scalar_value(v30))
    glam_results = kernel_682e6182cb15474fbd7eefb9fe8a8493_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, v20, v21, v22, v23, v24, glam_s_v25, v26, v27, v28, glam_s_v29, glam_s_v30)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v29, glam_s_v29)
    glam_scalar_store!(v30, glam_s_v30)
    return map(x -> x === glam_s_v30 ? v30 : x === glam_s_v29 ? v29 : x === glam_s_v25 ? v25 : x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 84
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30673_alt#30758_nnz_count#30762 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#37652 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ###frontier#30673_alt#30758_nnz_count#30762
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_5f9f20b9cda8439693892f74cb66271f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v25 .= 0.0
        v26 .= 0
        for v57 = 1:v28
            for v58 = 1:v30
                let v59 = v2[v58,v57]
                    if !isequal(v59,false)
                        v27 .= 0.0
                        for v60 = 1:v29
                            v27[] += ((v0[Finch.follow(v60),v57] * v1[v60,v58]) * v59)
                        end
                        v25[v58,v57] += v27[]
                        v26[] += !isequal(v27[],0.0)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v25,v1,v8,v9,v10,v11,v12,v13,v14,v2,v15,v16,v17,v18,v19,v20,v21,v0,v22,v23,v24,v26
    end
end)

function kernel_5f9f20b9cda8439693892f74cb66271f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_5f9f20b9cda8439693892f74cb66271f_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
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
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v21 ? v21 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 85
# arguments: ###frontier#30673_alt#30758_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30673_alt#30758_stored#30829 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_use_dense#30822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30673_to_sparse#30830 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_to_sparse#30830, ##frontier#30673_use_dense#30822, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_94a3d40561ef4529af8cffac2db8b9a6

# block kernel 86
# arguments: ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_use_dense#30822 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30822, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_77c30841030e4c01b5e792597e6d10c3

# block kernel 87
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_use_dense#30822 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#37741 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_use_dense#30822, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_f6b8eab4307a4dd09fed5942eac7519c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v26 .= 0.0
        for v57 = 1:v28
            for v58 = 1:v30
                let v59 = v2[v58,v57]
                    if !isequal(v59,false)
                        v27 .= 0.0
                        for v60 = 1:v29
                            v27[] += ((v0[Finch.follow(v60),v57] * v1[v60,v58]) * v59)
                        end
                        if !isequal(v27[],0.0)
                            v26[v58,v57] += v27[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v26,v15,v2,v16,v17,v18,v19,v20,v21,v22,v0,v23,v24,v25
    end
end)

function kernel_f6b8eab4307a4dd09fed5942eac7519c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_f6b8eab4307a4dd09fed5942eac7519c_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 88
# arguments: ##frontier#30673_use_dense#30822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_dc99c14f8b7e40b4ad9b50b9e6259771

# block kernel 89
# arguments: ##frontier#30673_stored#30720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_stored#30721 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#30722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#30719 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #frontier_use_dense#30719, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Scalar{0.0, Float64}(0.0)
        v30 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_fb6f30fc8e6b48b88076db062f5538ca_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min((max(v0[],1) * max(v1[],1)),(finch_size(v2,0) * finch_size(v2,1)))
        v30[] := (v29[] > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v2,v30,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

function kernel_fb6f30fc8e6b48b88076db062f5538ca(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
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
    glam_s_v24 = Finch.Scalar{0, Int64}(glam_scalar_value(v24))
    glam_s_v29 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v29))
    glam_s_v30 = Finch.Scalar{false, Bool}(glam_scalar_value(v30))
    glam_results = kernel_fb6f30fc8e6b48b88076db062f5538ca_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, v21, v22, v23, glam_s_v24, v25, v26, v27, v28, glam_s_v29, glam_s_v30)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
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
    glam_scalar_store!(v24, glam_s_v24)
    glam_scalar_store!(v29, glam_s_v29)
    glam_scalar_store!(v30, glam_s_v30)
    return map(x -> x === glam_s_v30 ? v30 : x === glam_s_v29 ? v29 : x === glam_s_v24 ? v24 : x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 90
# arguments: ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#30714_nnz_count#30718 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ##frontier_alt#30714_nnz_count#30718
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_d441a1d36b2444cab0f1c92e009e9f90_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v26 .= 0.0
        v27 .= 0
        for v57 = 1:v28
            for v58 = 1:v29
                let v59 = v0[v58,v57]
                    v26[v58,v57] <<Finch.initwrite(0.0)>>= v59
                    v27[] += !isequal(v59,0.0)
                end
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13,v26,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v27
    end
end)

function kernel_d441a1d36b2444cab0f1c92e009e9f90(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v27 = Finch.Scalar{0, Int64}(glam_scalar_value(v27))
    glam_results = kernel_d441a1d36b2444cab0f1c92e009e9f90_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, v20, glam_s_v21, v22, v23, v24, v25, v26, glam_s_v27, v28, v29)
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
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v27, glam_s_v27)
    return map(x -> x === glam_s_v27 ? v27 : x === glam_s_v21 ? v21 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 91
# arguments: ##frontier_alt#30714_stored#30723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30714_stored#30724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30719 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#30725 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #frontier_to_sparse#30725, #frontier_use_dense#30719, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Scalar{false, Bool}(false)
        v30 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_2e6795bd1f9646c3809576d0ef35c4c5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v30 .= false
        v30[] <<Finch.initwrite(false)>>= !(v29[])
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v2,v30,v29,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

function kernel_2e6795bd1f9646c3809576d0ef35c4c5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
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
    glam_s_v24 = Finch.Scalar{0, Int64}(glam_scalar_value(v24))
    glam_s_v29 = Finch.Scalar{false, Bool}(glam_scalar_value(v29))
    glam_s_v30 = Finch.Scalar{false, Bool}(glam_scalar_value(v30))
    glam_results = kernel_2e6795bd1f9646c3809576d0ef35c4c5_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, v21, v22, v23, glam_s_v24, v25, v26, v27, v28, glam_s_v29, glam_s_v30)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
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
    glam_scalar_store!(v24, glam_s_v24)
    glam_scalar_store!(v29, glam_s_v29)
    glam_scalar_store!(v30, glam_s_v30)
    return map(x -> x === glam_s_v30 ? v30 : x === glam_s_v29 ? v29 : x === glam_s_v24 ? v24 : x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 92
# arguments: ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30719 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #frontier_use_dense#30719, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_0e6ee75bffb240ffbf9914c8204c4520_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v27 .= 0.0
        for v57 = 1:v28
            for v58 = 1:v29
                let v59 = v0[v58,v57]
                    if !isequal(v59,0.0)
                        v27[v58,v57] <<Finch.initwrite(0.0)>>= v59
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v27,v24,v25,v26
    end
end)

function kernel_0e6ee75bffb240ffbf9914c8204c4520(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_0e6ee75bffb240ffbf9914c8204c4520_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27, v28, v29)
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
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 93
# arguments: ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30719 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #frontier_use_dense#30719, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_0e6ee75bffb240ffbf9914c8204c4520

# block kernel 94
# arguments: ##frontier#30673_stored#30720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_stored#30721 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#30722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#30719 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #frontier_use_dense#30719, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_fb6f30fc8e6b48b88076db062f5538ca

# block kernel 95
# arguments: #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#30714_nnz_count#30718 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ##frontier_alt#30714_nnz_count#30718
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_f47fb5ed8e624d43a0c8cd9c120de475_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v26 .= 0.0
        v27 .= 0
        for v57 = 1:v28
            for v58 = 1:v29
                let v59 = v0[v58,v57]
                    v26[v58,v57] <<Finch.initwrite(0.0)>>= v59
                    v27[] += !isequal(v59,0.0)
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v26,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v27
    end
end)

function kernel_f47fb5ed8e624d43a0c8cd9c120de475(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v27 = Finch.Scalar{0, Int64}(glam_scalar_value(v27))
    glam_results = kernel_f47fb5ed8e624d43a0c8cd9c120de475_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, v20, glam_s_v21, v22, v23, v24, v25, v26, glam_s_v27, v28, v29)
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
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v27, glam_s_v27)
    return map(x -> x === glam_s_v27 ? v27 : x === glam_s_v21 ? v21 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 96
# arguments: ##frontier_alt#30714_stored#30723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30714_stored#30724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30719 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#30725 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #frontier_to_sparse#30725, #frontier_use_dense#30719, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_2e6795bd1f9646c3809576d0ef35c4c5

# block kernel 97
# arguments: #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30719 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #frontier_use_dense#30719, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_84d87e7c533d4d6fb290d67b7117b774_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v27 .= 0.0
        for v57 = 1:v28
            for v58 = 1:v29
                let v59 = v0[v58,v57]
                    if !isequal(v59,0.0)
                        v27[v58,v57] <<Finch.initwrite(0.0)>>= v59
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v19,v20,v21,v22,v23,v27,v24,v25,v26
    end
end)

function kernel_84d87e7c533d4d6fb290d67b7117b774(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_84d87e7c533d4d6fb290d67b7117b774_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27, v28, v29)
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
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 98
# arguments: #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30719 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #frontier_use_dense#30719, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_15a70e14010d454c867efe3c81a980dc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v27 .= 0.0
        for v57 = 1:v28
            for v58 = 1:v29
                let v59 = v0[v58,v57]
                    if !isequal(v59,0.0)
                        v27[v58,v57] <<Finch.initwrite(0.0)>>= v59
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v27,v24,v25,v26
    end
end)

function kernel_15a70e14010d454c867efe3c81a980dc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_15a70e14010d454c867efe3c81a980dc_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27, v28, v29)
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
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 99
# arguments: #frontier_use_dense#30719 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30717 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #frontier_in_dense#30717, #frontier_use_dense#30719, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_530696a77a0f4ba6b1c6615de430c9f3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v28 .= false
        v28[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27
    end
end)

function kernel_530696a77a0f4ba6b1c6615de430c9f3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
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
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v28 = Finch.Scalar{false, Bool}(glam_scalar_value(v28))
    glam_results = kernel_530696a77a0f4ba6b1c6615de430c9f3_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27, glam_s_v28)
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
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v28, glam_s_v28)
    return map(x -> x === glam_s_v28 ? v28 : x === glam_s_v23 ? v23 : x === glam_s_v17 ? v17 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 100
# arguments: #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30717 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #frontier_in_dense#30717, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Scalar{false, Bool}(false)
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_bb73f6bb97b6440bba192abe47583a1c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v28 .= false
        for v58 = 1:v29
            for v59 = 1:v30
                v28[] |= (v0[v59,v58] > 0.0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v28,v25,v26,v27
    end
end)

function kernel_bb73f6bb97b6440bba192abe47583a1c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v28 = Finch.Scalar{false, Bool}(glam_scalar_value(v28))
    glam_results = kernel_bb73f6bb97b6440bba192abe47583a1c_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27, glam_s_v28, v29, v30)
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
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v28, glam_s_v28)
    return map(x -> x === glam_s_v28 ? v28 : x === glam_s_v23 ? v23 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 101
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30704_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30704_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30673_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30673 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30714 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30717 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30726 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30704_stored#30710, ##G_T#30704_stored#30774, ##G_T#30704_stored#30788, ##G_T#30704_stored#30808, ##G_T#30704_stored#30826, ##frontier#30673_alt#30758, ##frontier#30673_in_dense#30761, #G_T#30704, #G_stored#30708, #G_stored#30765, #G_stored#30780, #G_stored#30797, #G_stored#30816, #frontier#30673, #frontier_alt#30714, #frontier_in_dense#30717, #unvisited_alt#30726, #unvisited_in_dense#30729, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Scalar{false, Bool}(false)
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_ae8b8b02ec0b4e9e9a104cdfed31350b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v28 .= false
        for v58 = 1:v29
            for v59 = 1:v30
                v28[] |= (v0[v59,v58] > 0.0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v0,v28,v25,v26,v27
    end
end)

function kernel_ae8b8b02ec0b4e9e9a104cdfed31350b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_s_v24 = Finch.Scalar{0, Int64}(glam_scalar_value(v24))
    glam_s_v28 = Finch.Scalar{false, Bool}(glam_scalar_value(v28))
    glam_results = kernel_ae8b8b02ec0b4e9e9a104cdfed31350b_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, v21, v22, v23, glam_s_v24, v25, v26, v27, glam_s_v28, v29, v30)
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
    glam_scalar_store!(v24, glam_s_v24)
    glam_scalar_store!(v28, glam_s_v28)
    return map(x -> x === glam_s_v28 ? v28 : x === glam_s_v24 ? v24 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 102
# arguments: #unvisited_in_dense#30729 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30673_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#30757 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30673_in_dense#30761, #unvisited_in_alt#30757, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_29eccb1e91c64273a149fac3d2eafd11_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_29eccb1e91c64273a149fac3d2eafd11(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_29eccb1e91c64273a149fac3d2eafd11_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 103
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#30696 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#30832 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30833 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #condition#30696, #init_arg#30832, #init_arg#30833, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_ff2e8fc28dbc443caab9d981d12f8564_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        for v26 = 1:v11
            for v27 = 1:v12
                v0[v27,v26] := 1.0
            end
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v1[] > 2)
        v9[] := finch_size(v2,0)
        v10[] := finch_size(v2,1)
        return v8,v9,v10,v3,v4,v5,v2,v0,v1,v6,v7
    end
end)

function kernel_ff2e8fc28dbc443caab9d981d12f8564(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_ff2e8fc28dbc443caab9d981d12f8564_scalars(v0, glam_s_v1, v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 104
# arguments: upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#30696 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#30844 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30845 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#30831, #W_in_dense#30834, #condition#30696, #init_arg#30844, #init_arg#30845, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_fdabcef429ba4c3c8356dc5637ce9296_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10[] := false
        v11[] := finch_size(v0,0)
        v12[] := finch_size(v0,1)
        return v1,v10,v2,v11,v12,v3,v4,v5,v6,v7,v8,v9,v0
    end
end)

function kernel_fdabcef429ba4c3c8356dc5637ce9296(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_fdabcef429ba4c3c8356dc5637ce9296_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 105
# arguments: #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#30696 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30846 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30831, #W_in_dense#30834, #condition#30696, #upd_alt#30843, #upd_in_dense#30846, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f1dc55bc6a074b74b9b08c147bdb77f5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_f1dc55bc6a074b74b9b08c147bdb77f5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_f1dc55bc6a074b74b9b08c147bdb77f5_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, v7, v8, glam_s_v9, v10, v11, glam_s_v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 106
# arguments: H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30697 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30698 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#30831, #init_arg#30697, #init_arg#30698, #upd_alt#30843, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_c27a32d2c196411eb3a5733545075a3b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := finch_size(v0,1)
        v11[] := finch_size(v0,2)
        return v1,v10,v11,v2,v3,v0,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_c27a32d2c196411eb3a5733545075a3b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_c27a32d2c196411eb3a5733545075a3b_scalars(v0, v1, v2, v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x, glam_results)
end

# block kernel 107
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30671 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30699 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_slice#30671, #W_alt#30831, #upd_alt#30843, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_506c7c3e7a3b4b02a4c2350e530e6bb1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v15,v16)
        v11[] := (v0[] - 1)
        v1 .= false
        for v33 = 1:v15
            for v34 = 1:v16
                let v35 = v2[v34,v33,identity(v11[] + 1)]
                    if !isequal(v35,false)
                        v1[v34,v33] <<Finch.initwrite(false)>>= v35
                    end
                end
            end
        end
        return v1,v3,v4,v5,v2,v6,v7,v8,v0,v9,v10
    end
end)

function kernel_506c7c3e7a3b4b02a4c2350e530e6bb1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v15, v16)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_506c7c3e7a3b4b02a4c2350e530e6bb1_scalars(glam_s_v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, glam_s_v11, v15, v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 108
# arguments: ##H_slice#30671_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#30671_stored#30838 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_slice#30671 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#30839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#30836 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#30671, #W_alt#30831, #W_use_dense#30836, #upd_alt#30843, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c4b4baa6b82e45529bbaff141bcef8b4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min((v0[] * v1[]),(finch_size(v2,0) * finch_size(v2,1)))
        v14[] := (v13[] > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v2,v14,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_c4b4baa6b82e45529bbaff141bcef8b4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_c4b4baa6b82e45529bbaff141bcef8b4_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, v6, v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 109
# arguments: #H_slice#30671 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#30831_nnz_count#30835 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#30831, #upd_alt#30843, G, H, S, W, bc_update, d, paths, upd, ##W_alt#30831_nnz_count#30835
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_0c4cefe136074fb29ddaea51b928d8f7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v10 .= 0.0
        v11 .= 0
        for v33 = 1:v12
            for v34 = 1:v13
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            v10[v34,v33] <<Finch.initwrite(0.0)>>= ifelse(v37,(v36 / v35),0.0)
                            v11[] += !isequal(ifelse(v37,(v36 / v35),0.0),0.0)
                        end
                    end
                end
            end
        end
        return v10,v3,v4,v5,v6,v7,v1,v8,v2,v9,v11
    end
end)

function kernel_0c4cefe136074fb29ddaea51b928d8f7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_0c4cefe136074fb29ddaea51b928d8f7_scalars(v0, v1, v2, v3, v4, v5, v6, v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x, glam_results)
end

# block kernel 110
# arguments: ##W_alt#30831_stored#30840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#30831_stored#30841 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#30836 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#30842 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30831, #W_to_sparse#30842, #W_use_dense#30836, #upd_alt#30843, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_298b941c552b4d398b2a8834528fe550_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v13,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_298b941c552b4d398b2a8834528fe550(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_298b941c552b4d398b2a8834528fe550_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, v6, v7, v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 111
# arguments: #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#30836 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30831, #W_use_dense#30836, #upd_alt#30843, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_c01c166496964cc98deedd8aa0228181_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0.0
        for v30 = 1:v11
            for v31 = 1:v12
                let v32 = v0[v31,v30]
                    if !isequal(v32,0.0)
                        v10[v31,v30] <<Finch.initwrite(0.0)>>= v32
                    end
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v10,v6,v7,v8,v9
    end
end)

function kernel_c01c166496964cc98deedd8aa0228181(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_c01c166496964cc98deedd8aa0228181_scalars(v0, glam_s_v1, v2, v3, v4, v5, v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 112
# arguments: #H_slice#30671 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#30836 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30831, #W_use_dense#30836, #upd_alt#30843, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_0012fcbb2b4b4fc9bdbdccfa7e5611a1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= 0.0
        for v33 = 1:v12
            for v34 = 1:v13
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            if !isequal(ifelse(v37,(v36 / v35),0.0),0.0)
                                v11[v34,v33] <<Finch.initwrite(0.0)>>= ifelse(v37,(v36 / v35),0.0)
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v11,v1,v9,v2,v10
    end
end)

function kernel_0012fcbb2b4b4fc9bdbdccfa7e5611a1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_0012fcbb2b4b4fc9bdbdccfa7e5611a1_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 113
# arguments: #W_use_dense#30836 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#30700 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30701 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#30831, #W_in_dense#30834, #W_use_dense#30836, #init_arg#30700, #init_arg#30701, #upd_alt#30843, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_e1c7a214927342a0b59ee0456677a636_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        v12[] := finch_size(v1,1)
        v13[] := finch_size(v1,2)
        return v2,v11,v0,v12,v13,v3,v4,v1,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_e1c7a214927342a0b59ee0456677a636(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_e1c7a214927342a0b59ee0456677a636_scalars(glam_s_v0, v1, v2, v3, v4, v5, v6, v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 114
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#30836 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30702 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_slice#30672, #W_alt#30831, #W_in_dense#30834, #W_use_dense#30836, #upd_alt#30843, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_e383492f296744189b567b519111475a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17,v18)
        v13[] := (v0[] - 2)
        v1 .= false
        for v35 = 1:v17
            for v36 = 1:v18
                let v37 = v2[v36,v35,identity(v13[] + 1)]
                    if !isequal(v37,false)
                        v1[v36,v35] <<Finch.initwrite(false)>>= v37
                    end
                end
            end
        end
        return v1,v3,v4,v5,v6,v7,v2,v8,v9,v10,v0,v11,v12
    end
end)

function kernel_e383492f296744189b567b519111475a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v17, v18)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_e383492f296744189b567b519111475a_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11, v12, glam_s_v13, v17, v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 115
# arguments: ##H_slice#30672_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#30672_stored#30850 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_slice#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#30851 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#30848 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#30672, #W_alt#30831, #W_in_dense#30834, #upd_alt#30843, #upd_use_dense#30848, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_2513f6d4819444aeabec5e797f43720e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min((v0[] * v1[]),(finch_size(v2,0) * finch_size(v2,1)))
        v15[] := (v14[] > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v4,v5,v2,v15,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_2513f6d4819444aeabec5e797f43720e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_2513f6d4819444aeabec5e797f43720e_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v5 ? v5 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 116
# arguments: #H_slice#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#30843_nnz_count#30847 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#30831, #W_in_dense#30834, #upd_alt#30843, G, H, S, W, bc_update, d, paths, upd, ##upd_alt#30843_nnz_count#30847
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_d0a464fed99a430aa6d4df9d13e5e8a9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v11 .= 0.0
        for v34 = 1:v13
            for v35 = 1:v14
                let v36 = v0[v35,v34]
                    if !isequal(v36,false)
                        for v37 = 1:v16
                            v11[v35,v34] += ifelse(v36,(v1[v37,v35] * v2[v37,v34]),0.0)
                        end
                    end
                end
            end
        end
        v12 .= 0
        for v38 = 1:v13
            for v39 = 1:v14
                v12[] += !isequal(v11[v39,v38],0.0)
            end
        end
        return v2,v3,v11,v1,v4,v5,v6,v7,v8,v9,v10,v12
    end
end)

function kernel_d0a464fed99a430aa6d4df9d13e5e8a9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_d0a464fed99a430aa6d4df9d13e5e8a9_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 117
# arguments: ##upd_alt#30843_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30843_stored#30853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#30848 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#30854 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30831, #W_in_dense#30834, #upd_alt#30843, #upd_to_sparse#30854, #upd_use_dense#30848, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_492cd52f4da948b4a8bdc96640dfb60d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v3,v4,v2,v14,v13,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_492cd52f4da948b4a8bdc96640dfb60d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_492cd52f4da948b4a8bdc96640dfb60d_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 118
# arguments: #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#30848 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30831, #W_in_dense#30834, #upd_alt#30843, #upd_use_dense#30848, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_f974fe7ef3534c828d95fbfced936d2c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= 0.0
        for v31 = 1:v12
            for v32 = 1:v13
                let v33 = v0[v32,v31]
                    if !isequal(v33,0.0)
                        v11[v32,v31] <<Finch.initwrite(0.0)>>= v33
                    end
                end
            end
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_f974fe7ef3534c828d95fbfced936d2c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_f974fe7ef3534c828d95fbfced936d2c_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 119
# arguments: #H_slice#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#30848 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30831, #W_in_dense#30834, #upd_alt#30843, #upd_use_dense#30848, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_89b15656462b4416815bad246a67e496_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= 0.0
        for v34 = 1:v13
            for v35 = 1:v14
                let v36 = v0[v35,v34]
                    if !isequal(v36,false)
                        for v37 = 1:v16
                            let v38 = v2[v37,v34]
                                let v39 = v1[v37,v35]
                                    if !isequal(ifelse(v36,(v39 * v38),0.0),0.0)
                                        v12[v35,v34] += ifelse(v36,(v39 * v38),0.0)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v1,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_89b15656462b4416815bad246a67e496(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_89b15656462b4416815bad246a67e496_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 120
# arguments: #upd_use_dense#30848 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30846 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30831, #W_in_dense#30834, #upd_alt#30843, #upd_in_dense#30846, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d4752e64ef4640fd83077bf6770014e2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_d4752e64ef4640fd83077bf6770014e2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_d4752e64ef4640fd83077bf6770014e2_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, v8, glam_s_v9, v10, v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 121
# arguments: ##H_slice#30672_stored#30856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#30672_stored#30857 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_slice#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#30858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#30672, #W_alt#30831, #W_in_dense#30834, #upd_alt#30843, #upd_use_dense#30855, G, H, S, W, bc_update, d, paths, upd
# reuses kernel_2513f6d4819444aeabec5e797f43720e

# block kernel 122
# arguments: #H_slice#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#30843_nnz_count#30847 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#30831, #W_in_dense#30834, #upd_alt#30843, G, H, S, W, bc_update, d, paths, upd, ##upd_alt#30843_nnz_count#30847
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_31efe34442fa422cbe1f96d77d98fb5a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v11 .= 0.0
        for v34 = 1:v13
            for v35 = 1:v14
                let v36 = v0[v35,v34]
                    if !isequal(v36,false)
                        for v37 = 1:v16
                            v11[v35,v34] += ifelse(v36,(v1[v37,v35] * v2[Finch.follow(v37),v34]),0.0)
                        end
                    end
                end
            end
        end
        v12 .= 0
        for v38 = 1:v13
            for v39 = 1:v14
                v12[] += !isequal(v11[v39,v38],0.0)
            end
        end
        return v3,v4,v11,v1,v5,v6,v2,v7,v8,v9,v10,v12
    end
end)

function kernel_31efe34442fa422cbe1f96d77d98fb5a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_31efe34442fa422cbe1f96d77d98fb5a_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 123
# arguments: ##upd_alt#30843_stored#30859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30843_stored#30860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#30861 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30831, #W_in_dense#30834, #upd_alt#30843, #upd_to_sparse#30861, #upd_use_dense#30855, G, H, S, W, bc_update, d, paths, upd
# reuses kernel_492cd52f4da948b4a8bdc96640dfb60d

# block kernel 124
# arguments: #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30831, #W_in_dense#30834, #upd_alt#30843, #upd_use_dense#30855, G, H, S, W, bc_update, d, paths, upd
# reuses kernel_f974fe7ef3534c828d95fbfced936d2c

# block kernel 125
# arguments: #H_slice#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30831, #W_in_dense#30834, #upd_alt#30843, #upd_use_dense#30855, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_88fc5d398c584d9082b33797c52071dc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= 0.0
        for v34 = 1:v13
            for v35 = 1:v14
                let v36 = v0[v35,v34]
                    if !isequal(v36,false)
                        for v37 = 1:v16
                            let v38 = v2[Finch.follow(v37),v34]
                                let v39 = v1[v37,v35]
                                    if !isequal(ifelse(v36,(v39 * v38),0.0),0.0)
                                        v12[v35,v34] += ifelse(v36,(v39 * v38),0.0)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v1,v7,v8,v2,v9,v10,v11,v12
    end
end)

function kernel_88fc5d398c584d9082b33797c52071dc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_88fc5d398c584d9082b33797c52071dc_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12, v13, v14, v16)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 126
# arguments: #upd_use_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30846 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30831, #W_in_dense#30834, #upd_alt#30843, #upd_in_dense#30846, G, H, S, W, bc_update, d, paths, upd
# reuses kernel_d4752e64ef4640fd83077bf6770014e2

# block kernel 127
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#30846 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30831, #W_in_dense#30834, #upd_alt#30843, #upd_in_dense#30846, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_ac5f8dc8392042b29f7641e2c9573441_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v31 = 1:v12
            for v32 = 1:v13
                v0[v32,v31] += (v1[v32,v31] * v2[v32,v31])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v9,v0,v10,v2,v11
    end
end)

function kernel_ac5f8dc8392042b29f7641e2c9573441(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_ac5f8dc8392042b29f7641e2c9573441_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 128
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30846 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#30831, #W_in_dense#30834, #upd_alt#30843, #upd_in_dense#30846, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_28dd01f9f7f04bc7a5cb998f8c1969b8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v31 = 1:v12
            for v32 = 1:v13
                v0[v32,v31] += (v1[v32,v31] * v2[v32,v31])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v2,v1
    end
end)

function kernel_28dd01f9f7f04bc7a5cb998f8c1969b8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_28dd01f9f7f04bc7a5cb998f8c1969b8_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 129
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30834 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30843 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30846 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#30675 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30696 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30831, #W_in_dense#30834, #condition#30696, #upd_alt#30843, #upd_in_dense#30846, G, H, S, W, bc_update, d, paths, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0720a7b1416b43cfa8a77c6a956cad17_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v9,v12,v10,v11
    end
end)

function kernel_0720a7b1416b43cfa8a77c6a956cad17(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_0720a7b1416b43cfa8a77c6a956cad17_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 130
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ns :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#30674 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_b8839648bd2848d79192fcd4803f6e57_scalars(v0,v1,v2,v3,v4,v7,v8)
        v2[] := finch_size(v0,0)
        v3 .= 0.0
        for v11 = 1:v7
            for v12 = 1:v8
                v3[v12] += v1[v12,v11]
            end
        end
        for v13 = 1:v8
            v4[v13] := (v3[v13] - v2[])
        end
        return v4
    end
end)

function kernel_b8839648bd2848d79192fcd4803f6e57(v0, v1, v2, v3, v4, v7, v8)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_results = kernel_b8839648bd2848d79192fcd4803f6e57_scalars(v0, v1, glam_s_v2, v3, v4, v7, v8)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x, glam_results)
end

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1, 1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1, 1)))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))
glam_alloc_9(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1)))

function betweenness(G, S)
    local _init_arg_30678, _init_arg_30679, paths, _init_arg_30680, _init_arg_30681, _init_arg_30682, H, _init_arg_30683, _init_arg_30684, unvisited, _unvisited_nnz_count_30730, _init_arg_30685, _init_arg_30686, bc_update, _init_arg_30687, _init_arg_30688, W, _init_arg_30689, _init_arg_30690, upd, frontier, d, nonempty, _init_arg_30692, _init_arg_30693, _frontier_30673, __G_T_30704_found_30862, _G_T_30704, __G_T_30704_staged_31054, _G_stored_30708, __G_T_30704_stored_30710, _init_arg_30715, _init_arg_30716, _frontier_alt_30714, __frontier_alt_30714_nnz_count_30718, _frontier_in_dense_30717, _init_arg_30727, _init_arg_30728, _unvisited_alt_30726, _unvisited_in_dense_30729, _init_arg_30759, _init_arg_30760, __frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, __frontier_30673_in_dense_30761, _G_stored_30765, __G_T_30704_stored_30774, _G_stored_30780, __G_T_30704_stored_30788, _G_stored_30797, __G_T_30704_stored_30808, _G_stored_30816, __G_T_30704_stored_30826, _init_arg_30695, _unvisited_stored_30732, _unvisited_stored_30733, _unvisited_est_30734, _unvisited_use_dense_30731, _unvisited_nnz_delta_31795, _unvisited_stored_30735, _unvisited_stored_30736, _unvisited_to_sparse_30737, __unvisited_alt_30726_stored_30738, __unvisited_alt_30726_stored_30739, _unvisited_est_30740, _unvisited_stored_30741, _unvisited_stored_30742, _unvisited_to_sparse_30743, _frontier_stored_30705, _unvisited_stored_30706, _frontier_stored_30707, _unvisited_stored_30709, _push_pull_cost_30711, _push_pull_cost_30712, _push_pull_condition_30713, _unvisited_stored_30764, _unvisited_stored_30766, __frontier_30673_est_30767, __frontier_30673_use_dense_30763, ___frontier_30673_alt_30758_stored_30768, ___frontier_30673_alt_30758_stored_30769, __frontier_30673_to_sparse_30770, _unvisited_stored_30772, _unvisited_stored_30773, __frontier_30673_est_30775, __frontier_30673_use_dense_30771, _short_circuit_33273, ___frontier_30673_alt_30758_stored_30776, ___frontier_30673_alt_30758_stored_30777, __frontier_30673_to_sparse_30778, _short_circuit_33362, __unvisited_alt_30726_stored_30781, __frontier_30673_est_30782, __frontier_30673_use_dense_30779, ___frontier_30673_alt_30758_stored_30783, ___frontier_30673_alt_30758_stored_30784, __frontier_30673_to_sparse_30785, __unvisited_alt_30726_stored_30787, __frontier_30673_est_30789, __frontier_30673_use_dense_30786, _short_circuit_34412, ___frontier_30673_alt_30758_stored_30790, ___frontier_30673_alt_30758_stored_30791, __frontier_30673_to_sparse_30792, _short_circuit_34501, _unvisited_stored_30745, _unvisited_stored_30746, _unvisited_est_30747, _unvisited_use_dense_30744, _unvisited_nnz_delta_35019, _unvisited_stored_30748, _unvisited_stored_30749, _unvisited_to_sparse_30750, __unvisited_alt_30726_stored_30751, __unvisited_alt_30726_stored_30752, _unvisited_est_30753, _unvisited_stored_30754, _unvisited_stored_30755, _unvisited_to_sparse_30756, _frontier_stored_30794, _unvisited_stored_30795, _frontier_stored_30796, _unvisited_stored_30798, __frontier_30673_est_30799, __frontier_30673_use_dense_30793, ___frontier_30673_alt_30758_stored_30800, ___frontier_30673_alt_30758_stored_30801, __frontier_30673_to_sparse_30802, _frontier_stored_30804, _unvisited_stored_30805, _unvisited_stored_30806, _frontier_stored_30807, __frontier_30673_est_30809, __frontier_30673_use_dense_30803, _short_circuit_36505, ___frontier_30673_alt_30758_stored_30810, ___frontier_30673_alt_30758_stored_30811, __frontier_30673_to_sparse_30812, _short_circuit_36594, _frontier_stored_30814, _frontier_stored_30815, __unvisited_alt_30726_stored_30817, __frontier_30673_est_30818, __frontier_30673_use_dense_30813, ___frontier_30673_alt_30758_stored_30819, ___frontier_30673_alt_30758_stored_30820, __frontier_30673_to_sparse_30821, _frontier_stored_30823, __unvisited_alt_30726_stored_30824, _frontier_stored_30825, __frontier_30673_est_30827, __frontier_30673_use_dense_30822, _short_circuit_37652, ___frontier_30673_alt_30758_stored_30828, ___frontier_30673_alt_30758_stored_30829, __frontier_30673_to_sparse_30830, _short_circuit_37741, __frontier_30673_stored_30720, __frontier_30673_stored_30721, _frontier_est_30722, _frontier_use_dense_30719, __frontier_alt_30714_stored_30723, __frontier_alt_30714_stored_30724, _frontier_to_sparse_30725, _unvisited_in_alt_30757, _condition_30696, _init_arg_30832, _init_arg_30833, _W_alt_30831, __W_alt_30831_nnz_count_30835, _W_in_dense_30834, _init_arg_30844, _init_arg_30845, _upd_alt_30843, __upd_alt_30843_nnz_count_30847, _upd_in_dense_30846, _init_arg_30697, _init_arg_30698, _H_slice_30671, _init_arg_30699, __H_slice_30671_stored_30837, __H_slice_30671_stored_30838, _W_est_30839, _W_use_dense_30836, __W_alt_30831_stored_30840, __W_alt_30831_stored_30841, _W_to_sparse_30842, _init_arg_30700, _init_arg_30701, _H_slice_30672, _init_arg_30702, __H_slice_30672_stored_30849, __H_slice_30672_stored_30850, _upd_est_30851, _upd_use_dense_30848, __upd_alt_30843_stored_30852, __upd_alt_30843_stored_30853, _upd_to_sparse_30854, __H_slice_30672_stored_30856, __H_slice_30672_stored_30857, _upd_est_30858, _upd_use_dense_30855, __upd_alt_30843_stored_30859, __upd_alt_30843_stored_30860, _upd_to_sparse_30861, _d_30675, ns, centrality, _centrality_30674
    glam_args = (G, S, )
    _init_arg_30678 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_30679 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_30678, _init_arg_30679, G, S, ) = kernel_9f4080b5983a4740b33589766add8b80(S, G, _init_arg_30678, _init_arg_30679)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30678[]) * Int(_init_arg_30679[]))), Int(_init_arg_30679[])), Int(_init_arg_30678[])))
    _init_arg_30678 = glam_release!(_init_arg_30678, glam_args)
    _init_arg_30679 = glam_release!(_init_arg_30679, glam_args)
    _init_arg_30680 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_30681 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_30682 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_30680, _init_arg_30681, _init_arg_30682, G, S, paths, ) = kernel_69aa4fbb6c4843ffb8028a21c07b8a05(G, S, paths, _init_arg_30680, _init_arg_30681, _init_arg_30682)
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_init_arg_30682[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(_init_arg_30681[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_init_arg_30681[])), Int(_init_arg_30680[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    _init_arg_30680 = glam_release!(_init_arg_30680, glam_args)
    _init_arg_30681 = glam_release!(_init_arg_30681, glam_args)
    _init_arg_30682 = glam_release!(_init_arg_30682, glam_args)
    _init_arg_30683 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_30684 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_30683, _init_arg_30684, G, H, S, paths, ) = kernel_849104a2e49e4f8f80880de7234b08e9(S, G, H, paths, _init_arg_30683, _init_arg_30684)
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_30683[]) * Int(_init_arg_30684[]))), Int(_init_arg_30684[])), Int(_init_arg_30683[])))
    _init_arg_30683 = glam_release!(_init_arg_30683, glam_args)
    _init_arg_30684 = glam_release!(_init_arg_30684, glam_args)
    _unvisited_nnz_count_30730 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_30730 = glam_release!(_unvisited_nnz_count_30730, glam_args)
    _init_arg_30685 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_30686 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_30685, _init_arg_30686, G, H, S, paths, unvisited, ) = kernel_94a1f6e1e4e74ac78c6d7dc42c178507(S, G, H, paths, unvisited, _init_arg_30685, _init_arg_30686)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30685[]) * Int(_init_arg_30686[]))), Int(_init_arg_30686[])), Int(_init_arg_30685[])))
    _init_arg_30685 = glam_release!(_init_arg_30685, glam_args)
    _init_arg_30686 = glam_release!(_init_arg_30686, glam_args)
    _init_arg_30687 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_30688 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_30687, _init_arg_30688, G, H, S, bc_update, paths, unvisited, ) = kernel_709168a86ef441dc9692fad7ab449e59(S, G, H, bc_update, paths, unvisited, _init_arg_30687, _init_arg_30688)
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30687[]) * Int(_init_arg_30688[]))), Int(_init_arg_30688[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30687[]) + 1)), zeros(Bool, Int(_init_arg_30687[]) * Int(_init_arg_30688[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30687[])))
    _init_arg_30687 = glam_release!(_init_arg_30687, glam_args)
    _init_arg_30688 = glam_release!(_init_arg_30688, glam_args)
    _init_arg_30689 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_30690 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_30689, _init_arg_30690, G, H, S, W, bc_update, paths, unvisited, ) = kernel_c1766819b974444ab2619501f70c324d(S, G, H, W, bc_update, paths, unvisited, _init_arg_30689, _init_arg_30690)
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30689[]) * Int(_init_arg_30690[]))), Int(_init_arg_30690[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30689[]) + 1)), zeros(Bool, Int(_init_arg_30689[]) * Int(_init_arg_30690[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30689[])))
    _init_arg_30689 = glam_release!(_init_arg_30689, glam_args)
    _init_arg_30690 = glam_release!(_init_arg_30690, glam_args)
    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_30692 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_30693 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _unvisited_nnz_count_30730 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_30692, _init_arg_30693, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, _unvisited_nnz_count_30730, ) = kernel_d6ddb56481d04925ad05c50b0e4eea60(S, paths, unvisited, G, H, W, bc_update, upd, frontier, d, nonempty, _init_arg_30692, _init_arg_30693, _unvisited_nnz_count_30730, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    _frontier_30673 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30692[]) * Int(_init_arg_30693[]))), Int(_init_arg_30693[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30692[]) + 1)), zeros(Bool, Int(_init_arg_30692[]) * Int(_init_arg_30693[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30692[])))
    _init_arg_30692 = glam_release!(_init_arg_30692, glam_args)
    _init_arg_30693 = glam_release!(_init_arg_30693, glam_args)
    __G_T_30704_found_30862 = glam_has_transpose(G, (1, 0,))
    if __G_T_30704_found_30862[]
        __G_T_30704_found_30862 = glam_release!(__G_T_30704_found_30862, glam_args)
        _G_T_30704 = glam_transpose(G, (1, 0,))
    else
        __G_T_30704_found_30862 = glam_release!(__G_T_30704_found_30862, glam_args)
        _G_T_30704 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), finch_size(G, 0), ))
        __G_T_30704_staged_31054 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), finch_size(G, 0), ))
        (_G_T_30704, _frontier_30673, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, ) = kernel_08a8ed969a264e47a47270821b34645d(G, _frontier_30673, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, _G_T_30704, __G_T_30704_staged_31054, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_30704_staged_31054, 0), finch_size(__G_T_30704_staged_31054, 1))
        __G_T_30704_staged_31054 = glam_release!(__G_T_30704_staged_31054, glam_args)
    end
    _G_stored_30708 = glam_dimension_size(G, 1)
    __G_T_30704_stored_30710 = glam_dimension_size(_G_T_30704, 1)
    _init_arg_30715 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_30716 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_30704_stored_30710, _G_T_30704, _G_stored_30708, _frontier_30673, _init_arg_30715, _init_arg_30716, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, ) = kernel_49b74de776474fde8ca4fb87b80b270a(frontier, __G_T_30704_stored_30710, _G_T_30704, _G_stored_30708, _frontier_30673, G, H, S, W, bc_update, d, nonempty, paths, unvisited, upd, _init_arg_30715, _init_arg_30716)
    _frontier_alt_30714 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30715[]) * Int(_init_arg_30716[]))), Int(_init_arg_30716[])), Int(_init_arg_30715[])))
    _init_arg_30715 = glam_release!(_init_arg_30715, glam_args)
    _init_arg_30716 = glam_release!(_init_arg_30716, glam_args)
    __frontier_alt_30714_nnz_count_30718 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_30717 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_30727 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_30728 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_30704_stored_30710, _G_T_30704, _G_stored_30708, _frontier_30673, _frontier_alt_30714, _frontier_in_dense_30717, _init_arg_30727, _init_arg_30728, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, ) = kernel_74ceed1d2cd44e028fab55e849688308(unvisited, __G_T_30704_stored_30710, _G_T_30704, _G_stored_30708, _frontier_30673, _frontier_alt_30714, G, H, S, W, bc_update, d, frontier, nonempty, paths, upd, _frontier_in_dense_30717, _init_arg_30727, _init_arg_30728)
    _unvisited_alt_30726 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_30727[]) * Int(_init_arg_30728[]))), Int(_init_arg_30728[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30727[]) + 1)), zeros(Bool, Int(_init_arg_30727[]) * Int(_init_arg_30728[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30727[])))
    _init_arg_30727 = glam_release!(_init_arg_30727, glam_args)
    _init_arg_30728 = glam_release!(_init_arg_30728, glam_args)
    _unvisited_in_dense_30729 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_30759 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_30760 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_30704_stored_30710, _G_T_30704, _G_stored_30708, _frontier_30673, _frontier_alt_30714, _frontier_in_dense_30717, _init_arg_30759, _init_arg_30760, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, ) = kernel_0758bc2e2b6d46dca3b3c7705299bdad(_frontier_30673, __G_T_30704_stored_30710, _G_T_30704, _G_stored_30708, _frontier_alt_30714, _frontier_in_dense_30717, _unvisited_alt_30726, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, _unvisited_in_dense_30729, _init_arg_30759, _init_arg_30760)
    __frontier_30673_alt_30758 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30759[]) * Int(_init_arg_30760[]))), Int(_init_arg_30760[])), Int(_init_arg_30759[])))
    _init_arg_30759 = glam_release!(_init_arg_30759, glam_args)
    _init_arg_30760 = glam_release!(_init_arg_30760, glam_args)
    ___frontier_30673_alt_30758_nnz_count_30762 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_30673_in_dense_30761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_30704_stored_30710, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _frontier_30673, _frontier_alt_30714, _frontier_in_dense_30717, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, ) = kernel_2df2a7a7ceae4b238a1c6eb5bc416165(__G_T_30704_stored_30710, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _frontier_30673, _frontier_alt_30714, _frontier_in_dense_30717, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, __frontier_30673_in_dense_30761)
    _G_stored_30765 = glam_dimension_size(G, 1)
    __G_T_30704_stored_30774 = glam_dimension_size(_G_T_30704, 1)
    _G_stored_30780 = glam_dimension_size(G, 1)
    __G_T_30704_stored_30788 = glam_dimension_size(_G_T_30704, 1)
    _G_stored_30797 = glam_dimension_size(G, 1)
    __G_T_30704_stored_30808 = glam_dimension_size(_G_T_30704, 1)
    _G_stored_30816 = glam_dimension_size(G, 1)
    __G_T_30704_stored_30826 = glam_dimension_size(_G_T_30704, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _frontier_in_dense_30717, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_56ae540cbea44efe9f6eb17903ed535a(d, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _frontier_in_dense_30717, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, frontier, paths, unvisited, upd)
        __frontier_30673_in_dense_30761 = glam_release!(__frontier_30673_in_dense_30761, glam_args)
        if _frontier_in_dense_30717[]
            _frontier_in_dense_30717 = glam_release!(_frontier_in_dense_30717, glam_args)
            _init_arg_30695 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_1698b2acb11344c693fe436f9c68a1b8(d, H, _frontier_alt_30714, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_alt_30726, _unvisited_in_dense_30729, G, S, W, bc_update, frontier, paths, unvisited, upd, _init_arg_30695, finch_size(_frontier_alt_30714, 0), finch_size(_frontier_alt_30714, 1))
            _init_arg_30695 = glam_release!(_init_arg_30695, glam_args)
            if _unvisited_in_dense_30729[]
                _unvisited_in_dense_30729 = glam_release!(_unvisited_in_dense_30729, glam_args)
                _unvisited_stored_30732 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 0)
                _unvisited_stored_30733 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 1)
                _unvisited_est_30734 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _unvisited_use_dense_30731 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_use_dense_30731, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_161989723c2a4ca79d7fab4655be9f40(_unvisited_stored_30732, _unvisited_stored_30733, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_est_30734, _unvisited_use_dense_30731)
                _unvisited_est_30734 = glam_release!(_unvisited_est_30734, glam_args)
                _unvisited_stored_30732 = glam_release!(_unvisited_stored_30732, glam_args)
                _unvisited_stored_30733 = glam_release!(_unvisited_stored_30733, glam_args)
                if _unvisited_use_dense_30731[]
                    _unvisited_nnz_delta_31795 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _unvisited_nnz_count_30730, ) = kernel_c9498c3f1a964920be66fc4dd72ead12(paths, _frontier_alt_30714, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_alt_30726, G, H, S, W, bc_update, d, frontier, upd, _unvisited_nnz_count_30730, _unvisited_nnz_delta_31795, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_nnz_delta_31795 = glam_release!(_unvisited_nnz_delta_31795, glam_args)
                    _unvisited_use_dense_30731 = glam_release!(_unvisited_use_dense_30731, glam_args)
                    _unvisited_stored_30735 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 0)
                    _unvisited_stored_30736 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 1)
                    _unvisited_use_dense_30731 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30737 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_to_sparse_30737, _unvisited_use_dense_30731, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_255d5699a3c141189fb3e3c50c8f5474(_unvisited_stored_30735, _unvisited_stored_30736, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_use_dense_30731, _unvisited_to_sparse_30737)
                    _unvisited_stored_30735 = glam_release!(_unvisited_stored_30735, glam_args)
                    _unvisited_stored_30736 = glam_release!(_unvisited_stored_30736, glam_args)
                    if _unvisited_to_sparse_30737[]
                        _unvisited_to_sparse_30737 = glam_release!(_unvisited_to_sparse_30737, glam_args)
                        _unvisited_alt_30726 = glam_release!(_unvisited_alt_30726, glam_args)
                        _unvisited_alt_30726 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_use_dense_30731, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_f5d998550284411db98faa639bdb92dd(unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_use_dense_30731, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_alt_30726, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30737 = glam_release!(_unvisited_to_sparse_30737, glam_args)
                    end
                else
                    _unvisited_alt_30726 = glam_release!(_unvisited_alt_30726, glam_args)
                    _unvisited_alt_30726 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(paths, 0), finch_size(paths, 1), ))
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_use_dense_30731, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_92d328e3cb6c4108b90ca2da6b313ae8(paths, _frontier_alt_30714, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_use_dense_30731, G, H, S, W, bc_update, d, frontier, upd, _unvisited_alt_30726, finch_size(paths, 0), finch_size(paths, 1))
                end
            else
                _unvisited_in_dense_30729 = glam_release!(_unvisited_in_dense_30729, glam_args)
                __unvisited_alt_30726_stored_30738 = glam_dimension_size(_unvisited_alt_30726, 0)
                __unvisited_alt_30726_stored_30739 = glam_dimension_size(_unvisited_alt_30726, 1)
                _unvisited_est_30740 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _unvisited_use_dense_30731 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_use_dense_30731, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_161989723c2a4ca79d7fab4655be9f40(__unvisited_alt_30726_stored_30738, __unvisited_alt_30726_stored_30739, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_est_30740, _unvisited_use_dense_30731)
                __unvisited_alt_30726_stored_30738 = glam_release!(__unvisited_alt_30726_stored_30738, glam_args)
                __unvisited_alt_30726_stored_30739 = glam_release!(__unvisited_alt_30726_stored_30739, glam_args)
                _unvisited_est_30740 = glam_release!(_unvisited_est_30740, glam_args)
                if _unvisited_use_dense_30731[]
                    _unvisited_nnz_count_30730 = glam_release!(_unvisited_nnz_count_30730, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(paths, 0), finch_size(paths, 1), ))
                    _unvisited_nnz_count_30730 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _unvisited_nnz_count_30730, ) = kernel_211ee0026950431485030e52b2d37233(paths, _frontier_alt_30714, _unvisited_alt_30726, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, G, H, S, W, bc_update, d, frontier, upd, unvisited, _unvisited_nnz_count_30730, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_use_dense_30731 = glam_release!(_unvisited_use_dense_30731, glam_args)
                    _unvisited_stored_30741 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 0)
                    _unvisited_stored_30742 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 1)
                    _unvisited_use_dense_30731 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30743 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_to_sparse_30743, _unvisited_use_dense_30731, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_255d5699a3c141189fb3e3c50c8f5474(_unvisited_stored_30741, _unvisited_stored_30742, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_use_dense_30731, _unvisited_to_sparse_30743)
                    _unvisited_stored_30741 = glam_release!(_unvisited_stored_30741, glam_args)
                    _unvisited_stored_30742 = glam_release!(_unvisited_stored_30742, glam_args)
                    if _unvisited_to_sparse_30743[]
                        _unvisited_to_sparse_30743 = glam_release!(_unvisited_to_sparse_30743, glam_args)
                        _unvisited_alt_30726 = glam_release!(_unvisited_alt_30726, glam_args)
                        _unvisited_alt_30726 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_use_dense_30731, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_f5d998550284411db98faa639bdb92dd(unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_use_dense_30731, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_alt_30726, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30743 = glam_release!(_unvisited_to_sparse_30743, glam_args)
                    end
                else
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_use_dense_30731, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_a37d2a10109344b382f2a9e75a046eb5(paths, _frontier_alt_30714, _unvisited_alt_30726, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_use_dense_30731, G, H, S, W, bc_update, d, frontier, unvisited, upd, finch_size(paths, 0), finch_size(paths, 1))
                end
            end
            _unvisited_in_dense_30729 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, _unvisited_use_dense_30731, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_00f2736f91444377b36b3f09d8d2019e(_unvisited_use_dense_30731, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _unvisited_in_dense_30729)
            _frontier_stored_30705 = glam_nnz(_frontier_alt_30714, __frontier_alt_30714_nnz_count_30718, 0)
            if _unvisited_use_dense_30731[]
                _unvisited_use_dense_30731 = glam_release!(_unvisited_use_dense_30731, glam_args)
                _unvisited_stored_30706 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 0)
                _frontier_stored_30707 = glam_nnz(_frontier_alt_30714, __frontier_alt_30714_nnz_count_30718, 1)
                _unvisited_stored_30709 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 1)
                _push_pull_cost_30711 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_cost_30712 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_condition_30713 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _push_pull_condition_30713, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_3e581ff3b7384e35b61ab08f41bd2898(_frontier_stored_30705, _unvisited_stored_30706, _frontier_stored_30707, G, _G_stored_30708, _unvisited_stored_30709, _G_T_30704, __G_T_30704_stored_30710, _frontier_alt_30714, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_alt_30726, _unvisited_in_dense_30729, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _push_pull_cost_30711, _push_pull_cost_30712, _push_pull_condition_30713)
                _frontier_stored_30705 = glam_release!(_frontier_stored_30705, glam_args)
                _frontier_stored_30707 = glam_release!(_frontier_stored_30707, glam_args)
                _push_pull_cost_30711 = glam_release!(_push_pull_cost_30711, glam_args)
                _push_pull_cost_30712 = glam_release!(_push_pull_cost_30712, glam_args)
                _unvisited_stored_30706 = glam_release!(_unvisited_stored_30706, glam_args)
                _unvisited_stored_30709 = glam_release!(_unvisited_stored_30709, glam_args)
                if _push_pull_condition_30713[]
                    _push_pull_condition_30713 = glam_release!(_push_pull_condition_30713, glam_args)
                    _unvisited_stored_30764 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 0)
                    _unvisited_stored_30766 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 1)
                    __frontier_30673_est_30767 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __frontier_30673_use_dense_30763 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30763, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_ec4dd8448a6840438b3567452c1c6230(_frontier_alt_30714, _unvisited_stored_30764, G, _G_stored_30765, _unvisited_stored_30766, __frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_T_30704, _G_stored_30708, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_alt_30726, _unvisited_in_dense_30729, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_est_30767, __frontier_30673_use_dense_30763)
                    __frontier_30673_est_30767 = glam_release!(__frontier_30673_est_30767, glam_args)
                    _unvisited_stored_30764 = glam_release!(_unvisited_stored_30764, glam_args)
                    _unvisited_stored_30766 = glam_release!(_unvisited_stored_30766, glam_args)
                    if __frontier_30673_use_dense_30763[]
                        ___frontier_30673_alt_30758_nnz_count_30762 = glam_release!(___frontier_30673_alt_30758_nnz_count_30762, glam_args)
                        __frontier_30673_alt_30758 = glam_release!(__frontier_30673_alt_30758, glam_args)
                        __frontier_30673_alt_30758 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_frontier_alt_30714, 0), finch_size(G, 1), ))
                        ___frontier_30673_alt_30758_nnz_count_30762 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ___frontier_30673_alt_30758_nnz_count_30762, ) = kernel_cc389088614c43bcad3bf6b0b5f0f285(_frontier_alt_30714, G, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_alt_30726, _unvisited_in_dense_30729, H, S, W, bc_update, d, frontier, paths, upd, __frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, finch_size(_frontier_alt_30714, 0), finch_size(_frontier_alt_30714, 1), finch_size(G, 1))
                        __frontier_30673_use_dense_30763 = glam_release!(__frontier_30673_use_dense_30763, glam_args)
                        ___frontier_30673_alt_30758_stored_30768 = glam_nnz(__frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, 0)
                        ___frontier_30673_alt_30758_stored_30769 = glam_nnz(__frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, 1)
                        __frontier_30673_use_dense_30763 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30673_to_sparse_30770 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_to_sparse_30770, __frontier_30673_use_dense_30763, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_94a3d40561ef4529af8cffac2db8b9a6(___frontier_30673_alt_30758_stored_30768, ___frontier_30673_alt_30758_stored_30769, __frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_use_dense_30763, __frontier_30673_to_sparse_30770)
                        ___frontier_30673_alt_30758_stored_30768 = glam_release!(___frontier_30673_alt_30758_stored_30768, glam_args)
                        ___frontier_30673_alt_30758_stored_30769 = glam_release!(___frontier_30673_alt_30758_stored_30769, glam_args)
                        if __frontier_30673_to_sparse_30770[]
                            __frontier_30673_to_sparse_30770 = glam_release!(__frontier_30673_to_sparse_30770, glam_args)
                            _frontier_30673 = glam_release!(_frontier_30673, glam_args)
                            _frontier_30673 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1), ))
                            (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30763, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_77c30841030e4c01b5e792597e6d10c3(__frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_use_dense_30763, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_30673, finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1))
                        else
                            __frontier_30673_to_sparse_30770 = glam_release!(__frontier_30673_to_sparse_30770, glam_args)
                        end
                    else
                        _frontier_30673 = glam_release!(_frontier_30673, glam_args)
                        _frontier_30673 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_30714, 0), finch_size(G, 1), ))
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30763, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_b6cd1e5fe45f4ee6b4ef99a13553c503(_frontier_alt_30714, G, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30763, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _unvisited_alt_30726, _unvisited_in_dense_30729, H, S, W, bc_update, d, frontier, paths, upd, _frontier_30673, finch_size(_frontier_alt_30714, 0), finch_size(_frontier_alt_30714, 1), finch_size(G, 1))
                    end
                    __frontier_30673_in_dense_30761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_dc99c14f8b7e40b4ad9b50b9e6259771(__frontier_30673_use_dense_30763, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_in_dense_30761)
                    __frontier_30673_use_dense_30763 = glam_release!(__frontier_30673_use_dense_30763, glam_args)
                else
                    _push_pull_condition_30713 = glam_release!(_push_pull_condition_30713, glam_args)
                    _unvisited_stored_30772 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 0)
                    _unvisited_stored_30773 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 1)
                    __frontier_30673_est_30775 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __frontier_30673_use_dense_30771 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30771, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_8b56dc1d09b244d7b5aad61465d02c7e(_frontier_alt_30714, _unvisited_stored_30772, _G_T_30704, _unvisited_stored_30773, __G_T_30704_stored_30774, __frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_est_30775, __frontier_30673_use_dense_30771)
                    __frontier_30673_est_30775 = glam_release!(__frontier_30673_est_30775, glam_args)
                    _unvisited_stored_30772 = glam_release!(_unvisited_stored_30772, glam_args)
                    _unvisited_stored_30773 = glam_release!(_unvisited_stored_30773, glam_args)
                    if __frontier_30673_use_dense_30771[]
                        ___frontier_30673_alt_30758_nnz_count_30762 = glam_release!(___frontier_30673_alt_30758_nnz_count_30762, glam_args)
                        __frontier_30673_alt_30758 = glam_release!(__frontier_30673_alt_30758, glam_args)
                        __frontier_30673_alt_30758 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_frontier_alt_30714, 0), finch_size(_G_T_30704, 0), ))
                        ___frontier_30673_alt_30758_nnz_count_30762 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_33273 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ___frontier_30673_alt_30758_nnz_count_30762, ) = kernel_d241a79e392848c6a5cbaa054edc9276(_frontier_alt_30714, _G_T_30704, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, upd, __frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, _short_circuit_33273, finch_size(_frontier_alt_30714, 0), finch_size(_frontier_alt_30714, 1), finch_size(_G_T_30704, 0))
                        __frontier_30673_use_dense_30771 = glam_release!(__frontier_30673_use_dense_30771, glam_args)
                        _short_circuit_33273 = glam_release!(_short_circuit_33273, glam_args)
                        ___frontier_30673_alt_30758_stored_30776 = glam_nnz(__frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, 0)
                        ___frontier_30673_alt_30758_stored_30777 = glam_nnz(__frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, 1)
                        __frontier_30673_use_dense_30771 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30673_to_sparse_30778 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_to_sparse_30778, __frontier_30673_use_dense_30771, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_94a3d40561ef4529af8cffac2db8b9a6(___frontier_30673_alt_30758_stored_30776, ___frontier_30673_alt_30758_stored_30777, __frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_use_dense_30771, __frontier_30673_to_sparse_30778)
                        ___frontier_30673_alt_30758_stored_30776 = glam_release!(___frontier_30673_alt_30758_stored_30776, glam_args)
                        ___frontier_30673_alt_30758_stored_30777 = glam_release!(___frontier_30673_alt_30758_stored_30777, glam_args)
                        if __frontier_30673_to_sparse_30778[]
                            __frontier_30673_to_sparse_30778 = glam_release!(__frontier_30673_to_sparse_30778, glam_args)
                            _frontier_30673 = glam_release!(_frontier_30673, glam_args)
                            _frontier_30673 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1), ))
                            (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30771, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_77c30841030e4c01b5e792597e6d10c3(__frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_use_dense_30771, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_30673, finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1))
                        else
                            __frontier_30673_to_sparse_30778 = glam_release!(__frontier_30673_to_sparse_30778, glam_args)
                        end
                    else
                        _frontier_30673 = glam_release!(_frontier_30673, glam_args)
                        _frontier_30673 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_30714, 0), finch_size(_G_T_30704, 0), ))
                        _short_circuit_33362 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30771, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_619acaa76cf14b60a2bd7dd00f252d3c(_frontier_alt_30714, _G_T_30704, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30771, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, upd, _frontier_30673, _short_circuit_33362, finch_size(_frontier_alt_30714, 0), finch_size(_frontier_alt_30714, 1), finch_size(_G_T_30704, 0))
                        _short_circuit_33362 = glam_release!(_short_circuit_33362, glam_args)
                    end
                    __frontier_30673_in_dense_30761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_dc99c14f8b7e40b4ad9b50b9e6259771(__frontier_30673_use_dense_30771, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_in_dense_30761)
                    __frontier_30673_use_dense_30771 = glam_release!(__frontier_30673_use_dense_30771, glam_args)
                end
            else
                _unvisited_use_dense_30731 = glam_release!(_unvisited_use_dense_30731, glam_args)
                _unvisited_stored_30706 = glam_dimension_size(_unvisited_alt_30726, 0)
                _frontier_stored_30707 = glam_nnz(_frontier_alt_30714, __frontier_alt_30714_nnz_count_30718, 1)
                _unvisited_stored_30709 = glam_dimension_size(_unvisited_alt_30726, 1)
                _push_pull_cost_30711 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_cost_30712 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_condition_30713 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _push_pull_condition_30713, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_3e581ff3b7384e35b61ab08f41bd2898(_frontier_stored_30705, _unvisited_stored_30706, _frontier_stored_30707, G, _G_stored_30708, _unvisited_stored_30709, _G_T_30704, __G_T_30704_stored_30710, _frontier_alt_30714, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_alt_30726, _unvisited_in_dense_30729, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _push_pull_cost_30711, _push_pull_cost_30712, _push_pull_condition_30713)
                _frontier_stored_30705 = glam_release!(_frontier_stored_30705, glam_args)
                _frontier_stored_30707 = glam_release!(_frontier_stored_30707, glam_args)
                _push_pull_cost_30711 = glam_release!(_push_pull_cost_30711, glam_args)
                _push_pull_cost_30712 = glam_release!(_push_pull_cost_30712, glam_args)
                _unvisited_stored_30706 = glam_release!(_unvisited_stored_30706, glam_args)
                _unvisited_stored_30709 = glam_release!(_unvisited_stored_30709, glam_args)
                if _push_pull_condition_30713[]
                    _push_pull_condition_30713 = glam_release!(_push_pull_condition_30713, glam_args)
                    __unvisited_alt_30726_stored_30781 = glam_dimension_size(_unvisited_alt_30726, 1)
                    __frontier_30673_est_30782 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __frontier_30673_use_dense_30779 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30779, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_647d755c4e774449abbe51345dd8419d(_frontier_alt_30714, _unvisited_alt_30726, G, _G_stored_30780, __unvisited_alt_30726_stored_30781, __frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_in_dense_30729, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_est_30782, __frontier_30673_use_dense_30779)
                    __frontier_30673_est_30782 = glam_release!(__frontier_30673_est_30782, glam_args)
                    __unvisited_alt_30726_stored_30781 = glam_release!(__unvisited_alt_30726_stored_30781, glam_args)
                    if __frontier_30673_use_dense_30779[]
                        ___frontier_30673_alt_30758_nnz_count_30762 = glam_release!(___frontier_30673_alt_30758_nnz_count_30762, glam_args)
                        __frontier_30673_alt_30758 = glam_release!(__frontier_30673_alt_30758, glam_args)
                        __frontier_30673_alt_30758 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_frontier_alt_30714, 0), finch_size(G, 1), ))
                        ___frontier_30673_alt_30758_nnz_count_30762 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ___frontier_30673_alt_30758_nnz_count_30762, ) = kernel_7f8d875e7df04965868354b9df55084b(_frontier_alt_30714, G, _unvisited_alt_30726, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_in_dense_30729, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, finch_size(_frontier_alt_30714, 0), finch_size(_frontier_alt_30714, 1), finch_size(G, 1))
                        __frontier_30673_use_dense_30779 = glam_release!(__frontier_30673_use_dense_30779, glam_args)
                        ___frontier_30673_alt_30758_stored_30783 = glam_nnz(__frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, 0)
                        ___frontier_30673_alt_30758_stored_30784 = glam_nnz(__frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, 1)
                        __frontier_30673_use_dense_30779 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30673_to_sparse_30785 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_to_sparse_30785, __frontier_30673_use_dense_30779, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_94a3d40561ef4529af8cffac2db8b9a6(___frontier_30673_alt_30758_stored_30783, ___frontier_30673_alt_30758_stored_30784, __frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_use_dense_30779, __frontier_30673_to_sparse_30785)
                        ___frontier_30673_alt_30758_stored_30783 = glam_release!(___frontier_30673_alt_30758_stored_30783, glam_args)
                        ___frontier_30673_alt_30758_stored_30784 = glam_release!(___frontier_30673_alt_30758_stored_30784, glam_args)
                        if __frontier_30673_to_sparse_30785[]
                            __frontier_30673_to_sparse_30785 = glam_release!(__frontier_30673_to_sparse_30785, glam_args)
                            _frontier_30673 = glam_release!(_frontier_30673, glam_args)
                            _frontier_30673 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1), ))
                            (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30779, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_77c30841030e4c01b5e792597e6d10c3(__frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_use_dense_30779, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_30673, finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1))
                        else
                            __frontier_30673_to_sparse_30785 = glam_release!(__frontier_30673_to_sparse_30785, glam_args)
                        end
                    else
                        _frontier_30673 = glam_release!(_frontier_30673, glam_args)
                        _frontier_30673 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_30714, 0), finch_size(G, 1), ))
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30779, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_844b00075bae4ca69cdd9bab1c1d4585(_frontier_alt_30714, G, _unvisited_alt_30726, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30779, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _unvisited_in_dense_30729, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_30673, finch_size(_frontier_alt_30714, 0), finch_size(_frontier_alt_30714, 1), finch_size(G, 1))
                    end
                    __frontier_30673_in_dense_30761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_dc99c14f8b7e40b4ad9b50b9e6259771(__frontier_30673_use_dense_30779, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_in_dense_30761)
                    __frontier_30673_use_dense_30779 = glam_release!(__frontier_30673_use_dense_30779, glam_args)
                else
                    _push_pull_condition_30713 = glam_release!(_push_pull_condition_30713, glam_args)
                    __unvisited_alt_30726_stored_30787 = glam_dimension_size(_unvisited_alt_30726, 1)
                    __frontier_30673_est_30789 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __frontier_30673_use_dense_30786 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30786, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_52abda70246b49b9930920357224e6e2(_frontier_alt_30714, _unvisited_alt_30726, _G_T_30704, __unvisited_alt_30726_stored_30787, __G_T_30704_stored_30788, __frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_est_30789, __frontier_30673_use_dense_30786)
                    __frontier_30673_est_30789 = glam_release!(__frontier_30673_est_30789, glam_args)
                    __unvisited_alt_30726_stored_30787 = glam_release!(__unvisited_alt_30726_stored_30787, glam_args)
                    if __frontier_30673_use_dense_30786[]
                        ___frontier_30673_alt_30758_nnz_count_30762 = glam_release!(___frontier_30673_alt_30758_nnz_count_30762, glam_args)
                        __frontier_30673_alt_30758 = glam_release!(__frontier_30673_alt_30758, glam_args)
                        __frontier_30673_alt_30758 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_frontier_alt_30714, 0), finch_size(_G_T_30704, 0), ))
                        ___frontier_30673_alt_30758_nnz_count_30762 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_34412 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ___frontier_30673_alt_30758_nnz_count_30762, ) = kernel_16df31db0a6e4647b6a7efe57176537d(_frontier_alt_30714, _G_T_30704, _unvisited_alt_30726, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, _short_circuit_34412, finch_size(_frontier_alt_30714, 0), finch_size(_frontier_alt_30714, 1), finch_size(_G_T_30704, 0))
                        __frontier_30673_use_dense_30786 = glam_release!(__frontier_30673_use_dense_30786, glam_args)
                        _short_circuit_34412 = glam_release!(_short_circuit_34412, glam_args)
                        ___frontier_30673_alt_30758_stored_30790 = glam_nnz(__frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, 0)
                        ___frontier_30673_alt_30758_stored_30791 = glam_nnz(__frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, 1)
                        __frontier_30673_use_dense_30786 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30673_to_sparse_30792 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_to_sparse_30792, __frontier_30673_use_dense_30786, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_94a3d40561ef4529af8cffac2db8b9a6(___frontier_30673_alt_30758_stored_30790, ___frontier_30673_alt_30758_stored_30791, __frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_use_dense_30786, __frontier_30673_to_sparse_30792)
                        ___frontier_30673_alt_30758_stored_30790 = glam_release!(___frontier_30673_alt_30758_stored_30790, glam_args)
                        ___frontier_30673_alt_30758_stored_30791 = glam_release!(___frontier_30673_alt_30758_stored_30791, glam_args)
                        if __frontier_30673_to_sparse_30792[]
                            __frontier_30673_to_sparse_30792 = glam_release!(__frontier_30673_to_sparse_30792, glam_args)
                            _frontier_30673 = glam_release!(_frontier_30673, glam_args)
                            _frontier_30673 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1), ))
                            (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30786, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_77c30841030e4c01b5e792597e6d10c3(__frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_use_dense_30786, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_30673, finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1))
                        else
                            __frontier_30673_to_sparse_30792 = glam_release!(__frontier_30673_to_sparse_30792, glam_args)
                        end
                    else
                        _frontier_30673 = glam_release!(_frontier_30673, glam_args)
                        _frontier_30673 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_30714, 0), finch_size(_G_T_30704, 0), ))
                        _short_circuit_34501 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30786, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_56d52dbb06874fad898676f1225f7c8f(_frontier_alt_30714, _G_T_30704, _unvisited_alt_30726, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30786, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_30673, _short_circuit_34501, finch_size(_frontier_alt_30714, 0), finch_size(_frontier_alt_30714, 1), finch_size(_G_T_30704, 0))
                        _short_circuit_34501 = glam_release!(_short_circuit_34501, glam_args)
                    end
                    __frontier_30673_in_dense_30761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_dc99c14f8b7e40b4ad9b50b9e6259771(__frontier_30673_use_dense_30786, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_in_dense_30761)
                    __frontier_30673_use_dense_30786 = glam_release!(__frontier_30673_use_dense_30786, glam_args)
                end
            end
        else
            _frontier_in_dense_30717 = glam_release!(_frontier_in_dense_30717, glam_args)
            _init_arg_30695 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_8567a8f1aa8c435e87f352a889ee3071(d, H, frontier, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, S, W, bc_update, paths, unvisited, upd, _init_arg_30695, finch_size(frontier, 0), finch_size(frontier, 1))
            _init_arg_30695 = glam_release!(_init_arg_30695, glam_args)
            if _unvisited_in_dense_30729[]
                _unvisited_in_dense_30729 = glam_release!(_unvisited_in_dense_30729, glam_args)
                _unvisited_stored_30745 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 0)
                _unvisited_stored_30746 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 1)
                _unvisited_est_30747 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _unvisited_use_dense_30744 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_use_dense_30744, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_161989723c2a4ca79d7fab4655be9f40(_unvisited_stored_30745, _unvisited_stored_30746, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_est_30747, _unvisited_use_dense_30744)
                _unvisited_est_30747 = glam_release!(_unvisited_est_30747, glam_args)
                _unvisited_stored_30745 = glam_release!(_unvisited_stored_30745, glam_args)
                _unvisited_stored_30746 = glam_release!(_unvisited_stored_30746, glam_args)
                if _unvisited_use_dense_30744[]
                    _unvisited_nnz_delta_35019 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _unvisited_nnz_count_30730, ) = kernel_3827990e096947c3abb3d9291540caae(paths, frontier, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, G, H, S, W, bc_update, d, upd, _unvisited_nnz_count_30730, _unvisited_nnz_delta_35019, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_nnz_delta_35019 = glam_release!(_unvisited_nnz_delta_35019, glam_args)
                    _unvisited_use_dense_30744 = glam_release!(_unvisited_use_dense_30744, glam_args)
                    _unvisited_stored_30748 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 0)
                    _unvisited_stored_30749 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 1)
                    _unvisited_use_dense_30744 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30750 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_to_sparse_30750, _unvisited_use_dense_30744, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_255d5699a3c141189fb3e3c50c8f5474(_unvisited_stored_30748, _unvisited_stored_30749, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_use_dense_30744, _unvisited_to_sparse_30750)
                    _unvisited_stored_30748 = glam_release!(_unvisited_stored_30748, glam_args)
                    _unvisited_stored_30749 = glam_release!(_unvisited_stored_30749, glam_args)
                    if _unvisited_to_sparse_30750[]
                        _unvisited_to_sparse_30750 = glam_release!(_unvisited_to_sparse_30750, glam_args)
                        _unvisited_alt_30726 = glam_release!(_unvisited_alt_30726, glam_args)
                        _unvisited_alt_30726 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_use_dense_30744, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_f5d998550284411db98faa639bdb92dd(unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_use_dense_30744, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_alt_30726, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30750 = glam_release!(_unvisited_to_sparse_30750, glam_args)
                    end
                else
                    _unvisited_alt_30726 = glam_release!(_unvisited_alt_30726, glam_args)
                    _unvisited_alt_30726 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(paths, 0), finch_size(paths, 1), ))
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_use_dense_30744, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_d519ffaf1cd047d8acdc6e1c1e15e469(paths, frontier, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_use_dense_30744, G, H, S, W, bc_update, d, upd, _unvisited_alt_30726, finch_size(paths, 0), finch_size(paths, 1))
                end
            else
                _unvisited_in_dense_30729 = glam_release!(_unvisited_in_dense_30729, glam_args)
                __unvisited_alt_30726_stored_30751 = glam_dimension_size(_unvisited_alt_30726, 0)
                __unvisited_alt_30726_stored_30752 = glam_dimension_size(_unvisited_alt_30726, 1)
                _unvisited_est_30753 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _unvisited_use_dense_30744 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_use_dense_30744, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_161989723c2a4ca79d7fab4655be9f40(__unvisited_alt_30726_stored_30751, __unvisited_alt_30726_stored_30752, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_est_30753, _unvisited_use_dense_30744)
                __unvisited_alt_30726_stored_30751 = glam_release!(__unvisited_alt_30726_stored_30751, glam_args)
                __unvisited_alt_30726_stored_30752 = glam_release!(__unvisited_alt_30726_stored_30752, glam_args)
                _unvisited_est_30753 = glam_release!(_unvisited_est_30753, glam_args)
                if _unvisited_use_dense_30744[]
                    _unvisited_nnz_count_30730 = glam_release!(_unvisited_nnz_count_30730, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(paths, 0), finch_size(paths, 1), ))
                    _unvisited_nnz_count_30730 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _unvisited_nnz_count_30730, ) = kernel_d896fff1b69641149e2df218bca69ddf(paths, frontier, _unvisited_alt_30726, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, G, H, S, W, bc_update, d, upd, unvisited, _unvisited_nnz_count_30730, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_use_dense_30744 = glam_release!(_unvisited_use_dense_30744, glam_args)
                    _unvisited_stored_30754 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 0)
                    _unvisited_stored_30755 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 1)
                    _unvisited_use_dense_30744 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30756 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_to_sparse_30756, _unvisited_use_dense_30744, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_255d5699a3c141189fb3e3c50c8f5474(_unvisited_stored_30754, _unvisited_stored_30755, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_use_dense_30744, _unvisited_to_sparse_30756)
                    _unvisited_stored_30754 = glam_release!(_unvisited_stored_30754, glam_args)
                    _unvisited_stored_30755 = glam_release!(_unvisited_stored_30755, glam_args)
                    if _unvisited_to_sparse_30756[]
                        _unvisited_to_sparse_30756 = glam_release!(_unvisited_to_sparse_30756, glam_args)
                        _unvisited_alt_30726 = glam_release!(_unvisited_alt_30726, glam_args)
                        _unvisited_alt_30726 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_use_dense_30744, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_f5d998550284411db98faa639bdb92dd(unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_use_dense_30744, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_alt_30726, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30756 = glam_release!(_unvisited_to_sparse_30756, glam_args)
                    end
                else
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_use_dense_30744, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_a8a1d4b51f834ea8b18e3b694236edcd(paths, frontier, _unvisited_alt_30726, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_use_dense_30744, G, H, S, W, bc_update, d, unvisited, upd, finch_size(paths, 0), finch_size(paths, 1))
                end
            end
            _unvisited_in_dense_30729 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, _unvisited_use_dense_30744, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_00f2736f91444377b36b3f09d8d2019e(_unvisited_use_dense_30744, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _unvisited_in_dense_30729)
            _frontier_stored_30705 = glam_dimension_size(frontier, 0)
            if _unvisited_use_dense_30744[]
                _unvisited_use_dense_30744 = glam_release!(_unvisited_use_dense_30744, glam_args)
                _unvisited_stored_30706 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 0)
                _frontier_stored_30707 = glam_dimension_size(frontier, 1)
                _unvisited_stored_30709 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 1)
                _push_pull_cost_30711 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_cost_30712 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_condition_30713 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _push_pull_condition_30713, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_47b40bb11f34474e87d5ecc4818a3701(_frontier_stored_30705, _unvisited_stored_30706, _frontier_stored_30707, G, _G_stored_30708, _unvisited_stored_30709, _G_T_30704, __G_T_30704_stored_30710, frontier, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, H, S, W, bc_update, d, paths, unvisited, upd, _push_pull_cost_30711, _push_pull_cost_30712, _push_pull_condition_30713)
                _frontier_stored_30705 = glam_release!(_frontier_stored_30705, glam_args)
                _frontier_stored_30707 = glam_release!(_frontier_stored_30707, glam_args)
                _push_pull_cost_30711 = glam_release!(_push_pull_cost_30711, glam_args)
                _push_pull_cost_30712 = glam_release!(_push_pull_cost_30712, glam_args)
                _unvisited_stored_30706 = glam_release!(_unvisited_stored_30706, glam_args)
                _unvisited_stored_30709 = glam_release!(_unvisited_stored_30709, glam_args)
                if _push_pull_condition_30713[]
                    _push_pull_condition_30713 = glam_release!(_push_pull_condition_30713, glam_args)
                    _frontier_stored_30794 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_30795 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 0)
                    _frontier_stored_30796 = glam_dimension_size(frontier, 1)
                    _unvisited_stored_30798 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 1)
                    __frontier_30673_est_30799 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __frontier_30673_use_dense_30793 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30793, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_c216c0c803aa4cb1a77bee15b06f1db0(_frontier_stored_30794, _unvisited_stored_30795, _frontier_stored_30796, G, _G_stored_30797, _unvisited_stored_30798, __frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_est_30799, __frontier_30673_use_dense_30793)
                    __frontier_30673_est_30799 = glam_release!(__frontier_30673_est_30799, glam_args)
                    _frontier_stored_30794 = glam_release!(_frontier_stored_30794, glam_args)
                    _frontier_stored_30796 = glam_release!(_frontier_stored_30796, glam_args)
                    _unvisited_stored_30795 = glam_release!(_unvisited_stored_30795, glam_args)
                    _unvisited_stored_30798 = glam_release!(_unvisited_stored_30798, glam_args)
                    if __frontier_30673_use_dense_30793[]
                        ___frontier_30673_alt_30758_nnz_count_30762 = glam_release!(___frontier_30673_alt_30758_nnz_count_30762, glam_args)
                        __frontier_30673_alt_30758 = glam_release!(__frontier_30673_alt_30758, glam_args)
                        __frontier_30673_alt_30758 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_30673_alt_30758_nnz_count_30762 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ___frontier_30673_alt_30758_nnz_count_30762, ) = kernel_3797472c943148be8220592ec14e0969(frontier, G, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, H, S, W, bc_update, d, paths, upd, __frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_30673_use_dense_30793 = glam_release!(__frontier_30673_use_dense_30793, glam_args)
                        ___frontier_30673_alt_30758_stored_30800 = glam_nnz(__frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, 0)
                        ___frontier_30673_alt_30758_stored_30801 = glam_nnz(__frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, 1)
                        __frontier_30673_use_dense_30793 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30673_to_sparse_30802 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_to_sparse_30802, __frontier_30673_use_dense_30793, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_94a3d40561ef4529af8cffac2db8b9a6(___frontier_30673_alt_30758_stored_30800, ___frontier_30673_alt_30758_stored_30801, __frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_use_dense_30793, __frontier_30673_to_sparse_30802)
                        ___frontier_30673_alt_30758_stored_30800 = glam_release!(___frontier_30673_alt_30758_stored_30800, glam_args)
                        ___frontier_30673_alt_30758_stored_30801 = glam_release!(___frontier_30673_alt_30758_stored_30801, glam_args)
                        if __frontier_30673_to_sparse_30802[]
                            __frontier_30673_to_sparse_30802 = glam_release!(__frontier_30673_to_sparse_30802, glam_args)
                            _frontier_30673 = glam_release!(_frontier_30673, glam_args)
                            _frontier_30673 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1), ))
                            (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30793, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_77c30841030e4c01b5e792597e6d10c3(__frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_use_dense_30793, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_30673, finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1))
                        else
                            __frontier_30673_to_sparse_30802 = glam_release!(__frontier_30673_to_sparse_30802, glam_args)
                        end
                    else
                        _frontier_30673 = glam_release!(_frontier_30673, glam_args)
                        _frontier_30673 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30793, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_8763a4df3a4c4e35b6d98fe130bdbd1a(frontier, G, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30793, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, H, S, W, bc_update, d, paths, upd, _frontier_30673, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_30673_in_dense_30761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_dc99c14f8b7e40b4ad9b50b9e6259771(__frontier_30673_use_dense_30793, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_in_dense_30761)
                    __frontier_30673_use_dense_30793 = glam_release!(__frontier_30673_use_dense_30793, glam_args)
                else
                    _push_pull_condition_30713 = glam_release!(_push_pull_condition_30713, glam_args)
                    _frontier_stored_30804 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_30805 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 0)
                    _unvisited_stored_30806 = glam_nnz(unvisited, _unvisited_nnz_count_30730, 1)
                    _frontier_stored_30807 = glam_dimension_size(frontier, 1)
                    __frontier_30673_est_30809 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __frontier_30673_use_dense_30803 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30803, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_16d5f851900b443fa613a31fb889b0cf(_frontier_stored_30804, _unvisited_stored_30805, _G_T_30704, _unvisited_stored_30806, _frontier_stored_30807, __G_T_30704_stored_30808, frontier, __frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30826, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, paths, unvisited, upd, __frontier_30673_est_30809, __frontier_30673_use_dense_30803)
                    __frontier_30673_est_30809 = glam_release!(__frontier_30673_est_30809, glam_args)
                    _frontier_stored_30804 = glam_release!(_frontier_stored_30804, glam_args)
                    _frontier_stored_30807 = glam_release!(_frontier_stored_30807, glam_args)
                    _unvisited_stored_30805 = glam_release!(_unvisited_stored_30805, glam_args)
                    _unvisited_stored_30806 = glam_release!(_unvisited_stored_30806, glam_args)
                    if __frontier_30673_use_dense_30803[]
                        ___frontier_30673_alt_30758_nnz_count_30762 = glam_release!(___frontier_30673_alt_30758_nnz_count_30762, glam_args)
                        __frontier_30673_alt_30758 = glam_release!(__frontier_30673_alt_30758, glam_args)
                        __frontier_30673_alt_30758 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(frontier, 0), finch_size(_G_T_30704, 0), ))
                        ___frontier_30673_alt_30758_nnz_count_30762 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_36505 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ___frontier_30673_alt_30758_nnz_count_30762, ) = kernel_2df786dfabfe4c75817ffb09b084f6da(frontier, _G_T_30704, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, paths, upd, __frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, _short_circuit_36505, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_30704, 0))
                        __frontier_30673_use_dense_30803 = glam_release!(__frontier_30673_use_dense_30803, glam_args)
                        _short_circuit_36505 = glam_release!(_short_circuit_36505, glam_args)
                        ___frontier_30673_alt_30758_stored_30810 = glam_nnz(__frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, 0)
                        ___frontier_30673_alt_30758_stored_30811 = glam_nnz(__frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, 1)
                        __frontier_30673_use_dense_30803 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30673_to_sparse_30812 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_to_sparse_30812, __frontier_30673_use_dense_30803, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_94a3d40561ef4529af8cffac2db8b9a6(___frontier_30673_alt_30758_stored_30810, ___frontier_30673_alt_30758_stored_30811, __frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_use_dense_30803, __frontier_30673_to_sparse_30812)
                        ___frontier_30673_alt_30758_stored_30810 = glam_release!(___frontier_30673_alt_30758_stored_30810, glam_args)
                        ___frontier_30673_alt_30758_stored_30811 = glam_release!(___frontier_30673_alt_30758_stored_30811, glam_args)
                        if __frontier_30673_to_sparse_30812[]
                            __frontier_30673_to_sparse_30812 = glam_release!(__frontier_30673_to_sparse_30812, glam_args)
                            _frontier_30673 = glam_release!(_frontier_30673, glam_args)
                            _frontier_30673 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1), ))
                            (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30803, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_77c30841030e4c01b5e792597e6d10c3(__frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_use_dense_30803, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_30673, finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1))
                        else
                            __frontier_30673_to_sparse_30812 = glam_release!(__frontier_30673_to_sparse_30812, glam_args)
                        end
                    else
                        _frontier_30673 = glam_release!(_frontier_30673, glam_args)
                        _frontier_30673 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(_G_T_30704, 0), ))
                        _short_circuit_36594 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30803, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_96a7c959f4224ce3845bc1931d385465(frontier, _G_T_30704, unvisited, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30803, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, paths, upd, _frontier_30673, _short_circuit_36594, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_30704, 0))
                        _short_circuit_36594 = glam_release!(_short_circuit_36594, glam_args)
                    end
                    __frontier_30673_in_dense_30761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_dc99c14f8b7e40b4ad9b50b9e6259771(__frontier_30673_use_dense_30803, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_in_dense_30761)
                    __frontier_30673_use_dense_30803 = glam_release!(__frontier_30673_use_dense_30803, glam_args)
                end
            else
                _unvisited_use_dense_30744 = glam_release!(_unvisited_use_dense_30744, glam_args)
                _unvisited_stored_30706 = glam_dimension_size(_unvisited_alt_30726, 0)
                _frontier_stored_30707 = glam_dimension_size(frontier, 1)
                _unvisited_stored_30709 = glam_dimension_size(_unvisited_alt_30726, 1)
                _push_pull_cost_30711 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_cost_30712 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_condition_30713 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _push_pull_condition_30713, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_47b40bb11f34474e87d5ecc4818a3701(_frontier_stored_30705, _unvisited_stored_30706, _frontier_stored_30707, G, _G_stored_30708, _unvisited_stored_30709, _G_T_30704, __G_T_30704_stored_30710, frontier, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, H, S, W, bc_update, d, paths, unvisited, upd, _push_pull_cost_30711, _push_pull_cost_30712, _push_pull_condition_30713)
                _frontier_stored_30705 = glam_release!(_frontier_stored_30705, glam_args)
                _frontier_stored_30707 = glam_release!(_frontier_stored_30707, glam_args)
                _push_pull_cost_30711 = glam_release!(_push_pull_cost_30711, glam_args)
                _push_pull_cost_30712 = glam_release!(_push_pull_cost_30712, glam_args)
                _unvisited_stored_30706 = glam_release!(_unvisited_stored_30706, glam_args)
                _unvisited_stored_30709 = glam_release!(_unvisited_stored_30709, glam_args)
                if _push_pull_condition_30713[]
                    _push_pull_condition_30713 = glam_release!(_push_pull_condition_30713, glam_args)
                    _frontier_stored_30814 = glam_dimension_size(frontier, 0)
                    _frontier_stored_30815 = glam_dimension_size(frontier, 1)
                    __unvisited_alt_30726_stored_30817 = glam_dimension_size(_unvisited_alt_30726, 1)
                    __frontier_30673_est_30818 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __frontier_30673_use_dense_30813 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30813, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_27ba21a9d2784b1d8700721e6fa35275(_frontier_stored_30814, _unvisited_alt_30726, _frontier_stored_30815, G, _G_stored_30816, __unvisited_alt_30726_stored_30817, __frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _frontier_30673, _frontier_alt_30714, _unvisited_in_dense_30729, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_est_30818, __frontier_30673_use_dense_30813)
                    __frontier_30673_est_30818 = glam_release!(__frontier_30673_est_30818, glam_args)
                    __unvisited_alt_30726_stored_30817 = glam_release!(__unvisited_alt_30726_stored_30817, glam_args)
                    _frontier_stored_30814 = glam_release!(_frontier_stored_30814, glam_args)
                    _frontier_stored_30815 = glam_release!(_frontier_stored_30815, glam_args)
                    if __frontier_30673_use_dense_30813[]
                        ___frontier_30673_alt_30758_nnz_count_30762 = glam_release!(___frontier_30673_alt_30758_nnz_count_30762, glam_args)
                        __frontier_30673_alt_30758 = glam_release!(__frontier_30673_alt_30758, glam_args)
                        __frontier_30673_alt_30758 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_30673_alt_30758_nnz_count_30762 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ___frontier_30673_alt_30758_nnz_count_30762, ) = kernel_31c8c454db22493e80dfb4c5f118d3ee(frontier, G, _unvisited_alt_30726, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_in_dense_30729, H, S, W, bc_update, d, paths, unvisited, upd, __frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_30673_use_dense_30813 = glam_release!(__frontier_30673_use_dense_30813, glam_args)
                        ___frontier_30673_alt_30758_stored_30819 = glam_nnz(__frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, 0)
                        ___frontier_30673_alt_30758_stored_30820 = glam_nnz(__frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, 1)
                        __frontier_30673_use_dense_30813 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30673_to_sparse_30821 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_to_sparse_30821, __frontier_30673_use_dense_30813, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_94a3d40561ef4529af8cffac2db8b9a6(___frontier_30673_alt_30758_stored_30819, ___frontier_30673_alt_30758_stored_30820, __frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_use_dense_30813, __frontier_30673_to_sparse_30821)
                        ___frontier_30673_alt_30758_stored_30819 = glam_release!(___frontier_30673_alt_30758_stored_30819, glam_args)
                        ___frontier_30673_alt_30758_stored_30820 = glam_release!(___frontier_30673_alt_30758_stored_30820, glam_args)
                        if __frontier_30673_to_sparse_30821[]
                            __frontier_30673_to_sparse_30821 = glam_release!(__frontier_30673_to_sparse_30821, glam_args)
                            _frontier_30673 = glam_release!(_frontier_30673, glam_args)
                            _frontier_30673 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1), ))
                            (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30813, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_77c30841030e4c01b5e792597e6d10c3(__frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_use_dense_30813, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_30673, finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1))
                        else
                            __frontier_30673_to_sparse_30821 = glam_release!(__frontier_30673_to_sparse_30821, glam_args)
                        end
                    else
                        _frontier_30673 = glam_release!(_frontier_30673, glam_args)
                        _frontier_30673 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30813, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_dc64c781fdfd4b71a48adb6e62aef1c4(frontier, G, _unvisited_alt_30726, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30813, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_alt_30714, _unvisited_in_dense_30729, H, S, W, bc_update, d, paths, unvisited, upd, _frontier_30673, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_30673_in_dense_30761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_dc99c14f8b7e40b4ad9b50b9e6259771(__frontier_30673_use_dense_30813, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_in_dense_30761)
                    __frontier_30673_use_dense_30813 = glam_release!(__frontier_30673_use_dense_30813, glam_args)
                else
                    _push_pull_condition_30713 = glam_release!(_push_pull_condition_30713, glam_args)
                    _frontier_stored_30823 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_30726_stored_30824 = glam_dimension_size(_unvisited_alt_30726, 1)
                    _frontier_stored_30825 = glam_dimension_size(frontier, 1)
                    __frontier_30673_est_30827 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __frontier_30673_use_dense_30822 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30822, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_682e6182cb15474fbd7eefb9fe8a8493(_frontier_stored_30823, _unvisited_alt_30726, _G_T_30704, __unvisited_alt_30726_stored_30824, _frontier_stored_30825, __G_T_30704_stored_30826, frontier, __frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, paths, unvisited, upd, __frontier_30673_est_30827, __frontier_30673_use_dense_30822)
                    __frontier_30673_est_30827 = glam_release!(__frontier_30673_est_30827, glam_args)
                    __unvisited_alt_30726_stored_30824 = glam_release!(__unvisited_alt_30726_stored_30824, glam_args)
                    _frontier_stored_30823 = glam_release!(_frontier_stored_30823, glam_args)
                    _frontier_stored_30825 = glam_release!(_frontier_stored_30825, glam_args)
                    if __frontier_30673_use_dense_30822[]
                        ___frontier_30673_alt_30758_nnz_count_30762 = glam_release!(___frontier_30673_alt_30758_nnz_count_30762, glam_args)
                        __frontier_30673_alt_30758 = glam_release!(__frontier_30673_alt_30758, glam_args)
                        __frontier_30673_alt_30758 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(frontier, 0), finch_size(_G_T_30704, 0), ))
                        ___frontier_30673_alt_30758_nnz_count_30762 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_37652 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ___frontier_30673_alt_30758_nnz_count_30762, ) = kernel_5f9f20b9cda8439693892f74cb66271f(frontier, _G_T_30704, _unvisited_alt_30726, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, paths, unvisited, upd, __frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, _short_circuit_37652, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_30704, 0))
                        __frontier_30673_use_dense_30822 = glam_release!(__frontier_30673_use_dense_30822, glam_args)
                        _short_circuit_37652 = glam_release!(_short_circuit_37652, glam_args)
                        ___frontier_30673_alt_30758_stored_30828 = glam_nnz(__frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, 0)
                        ___frontier_30673_alt_30758_stored_30829 = glam_nnz(__frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, 1)
                        __frontier_30673_use_dense_30822 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30673_to_sparse_30830 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_to_sparse_30830, __frontier_30673_use_dense_30822, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_94a3d40561ef4529af8cffac2db8b9a6(___frontier_30673_alt_30758_stored_30828, ___frontier_30673_alt_30758_stored_30829, __frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_use_dense_30822, __frontier_30673_to_sparse_30830)
                        ___frontier_30673_alt_30758_stored_30828 = glam_release!(___frontier_30673_alt_30758_stored_30828, glam_args)
                        ___frontier_30673_alt_30758_stored_30829 = glam_release!(___frontier_30673_alt_30758_stored_30829, glam_args)
                        if __frontier_30673_to_sparse_30830[]
                            __frontier_30673_to_sparse_30830 = glam_release!(__frontier_30673_to_sparse_30830, glam_args)
                            _frontier_30673 = glam_release!(_frontier_30673, glam_args)
                            _frontier_30673 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1), ))
                            (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30822, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_77c30841030e4c01b5e792597e6d10c3(__frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_use_dense_30822, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_30673, finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1))
                        else
                            __frontier_30673_to_sparse_30830 = glam_release!(__frontier_30673_to_sparse_30830, glam_args)
                        end
                    else
                        _frontier_30673 = glam_release!(_frontier_30673, glam_args)
                        _frontier_30673 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(_G_T_30704, 0), ))
                        _short_circuit_37741 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30822, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_f6b8eab4307a4dd09fed5942eac7519c(frontier, _G_T_30704, _unvisited_alt_30726, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_use_dense_30822, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_alt_30714, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, paths, unvisited, upd, _frontier_30673, _short_circuit_37741, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_30704, 0))
                        _short_circuit_37741 = glam_release!(_short_circuit_37741, glam_args)
                    end
                    __frontier_30673_in_dense_30761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_dc99c14f8b7e40b4ad9b50b9e6259771(__frontier_30673_use_dense_30822, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_30673_in_dense_30761)
                    __frontier_30673_use_dense_30822 = glam_release!(__frontier_30673_use_dense_30822, glam_args)
                end
            end
        end
        if __frontier_30673_in_dense_30761[]
            __frontier_30673_stored_30720 = glam_nnz(__frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, 0)
            __frontier_30673_stored_30721 = glam_nnz(__frontier_30673_alt_30758, ___frontier_30673_alt_30758_nnz_count_30762, 1)
            _frontier_est_30722 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _frontier_use_dense_30719 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _frontier_use_dense_30719, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_fb6f30fc8e6b48b88076db062f5538ca(__frontier_30673_stored_30720, __frontier_30673_stored_30721, _frontier_alt_30714, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_est_30722, _frontier_use_dense_30719)
            __frontier_30673_stored_30720 = glam_release!(__frontier_30673_stored_30720, glam_args)
            __frontier_30673_stored_30721 = glam_release!(__frontier_30673_stored_30721, glam_args)
            _frontier_est_30722 = glam_release!(_frontier_est_30722, glam_args)
            if _frontier_use_dense_30719[]
                __frontier_alt_30714_nnz_count_30718 = glam_release!(__frontier_alt_30714_nnz_count_30718, glam_args)
                _frontier_alt_30714 = glam_release!(_frontier_alt_30714, glam_args)
                _frontier_alt_30714 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1), ))
                __frontier_alt_30714_nnz_count_30718 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_alt_30714_nnz_count_30718, ) = kernel_d441a1d36b2444cab0f1c92e009e9f90(__frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_alt_30714, __frontier_alt_30714_nnz_count_30718, finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1))
                _frontier_use_dense_30719 = glam_release!(_frontier_use_dense_30719, glam_args)
                __frontier_alt_30714_stored_30723 = glam_nnz(_frontier_alt_30714, __frontier_alt_30714_nnz_count_30718, 0)
                __frontier_alt_30714_stored_30724 = glam_nnz(_frontier_alt_30714, __frontier_alt_30714_nnz_count_30718, 1)
                _frontier_use_dense_30719 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_30725 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _frontier_to_sparse_30725, _frontier_use_dense_30719, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_2e6795bd1f9646c3809576d0ef35c4c5(__frontier_alt_30714_stored_30723, __frontier_alt_30714_stored_30724, _frontier_alt_30714, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_use_dense_30719, _frontier_to_sparse_30725)
                __frontier_alt_30714_stored_30723 = glam_release!(__frontier_alt_30714_stored_30723, glam_args)
                __frontier_alt_30714_stored_30724 = glam_release!(__frontier_alt_30714_stored_30724, glam_args)
                if _frontier_to_sparse_30725[]
                    _frontier_to_sparse_30725 = glam_release!(_frontier_to_sparse_30725, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1), ))
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _frontier_use_dense_30719, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_0e6ee75bffb240ffbf9914c8204c4520(__frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _frontier_use_dense_30719, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, paths, unvisited, upd, frontier, finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1))
                else
                    _frontier_to_sparse_30725 = glam_release!(_frontier_to_sparse_30725, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1), ))
                (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _frontier_use_dense_30719, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_0e6ee75bffb240ffbf9914c8204c4520(__frontier_30673_alt_30758, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _frontier_use_dense_30719, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, paths, unvisited, upd, frontier, finch_size(__frontier_30673_alt_30758, 0), finch_size(__frontier_30673_alt_30758, 1))
            end
        else
            __frontier_30673_stored_30720 = glam_dimension_size(_frontier_30673, 0)
            __frontier_30673_stored_30721 = glam_dimension_size(_frontier_30673, 1)
            _frontier_est_30722 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _frontier_use_dense_30719 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _frontier_use_dense_30719, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_fb6f30fc8e6b48b88076db062f5538ca(__frontier_30673_stored_30720, __frontier_30673_stored_30721, _frontier_alt_30714, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_est_30722, _frontier_use_dense_30719)
            __frontier_30673_stored_30720 = glam_release!(__frontier_30673_stored_30720, glam_args)
            __frontier_30673_stored_30721 = glam_release!(__frontier_30673_stored_30721, glam_args)
            _frontier_est_30722 = glam_release!(_frontier_est_30722, glam_args)
            if _frontier_use_dense_30719[]
                __frontier_alt_30714_nnz_count_30718 = glam_release!(__frontier_alt_30714_nnz_count_30718, glam_args)
                _frontier_alt_30714 = glam_release!(_frontier_alt_30714, glam_args)
                _frontier_alt_30714 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_frontier_30673, 0), finch_size(_frontier_30673, 1), ))
                __frontier_alt_30714_nnz_count_30718 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_alt_30714_nnz_count_30718, ) = kernel_f47fb5ed8e624d43a0c8cd9c120de475(_frontier_30673, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_alt_30714, __frontier_alt_30714_nnz_count_30718, finch_size(_frontier_30673, 0), finch_size(_frontier_30673, 1))
                _frontier_use_dense_30719 = glam_release!(_frontier_use_dense_30719, glam_args)
                __frontier_alt_30714_stored_30723 = glam_nnz(_frontier_alt_30714, __frontier_alt_30714_nnz_count_30718, 0)
                __frontier_alt_30714_stored_30724 = glam_nnz(_frontier_alt_30714, __frontier_alt_30714_nnz_count_30718, 1)
                _frontier_use_dense_30719 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_30725 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _frontier_to_sparse_30725, _frontier_use_dense_30719, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_2e6795bd1f9646c3809576d0ef35c4c5(__frontier_alt_30714_stored_30723, __frontier_alt_30714_stored_30724, _frontier_alt_30714, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_use_dense_30719, _frontier_to_sparse_30725)
                __frontier_alt_30714_stored_30723 = glam_release!(__frontier_alt_30714_stored_30723, glam_args)
                __frontier_alt_30714_stored_30724 = glam_release!(__frontier_alt_30714_stored_30724, glam_args)
                if _frontier_to_sparse_30725[]
                    _frontier_to_sparse_30725 = glam_release!(_frontier_to_sparse_30725, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_30714, 0), finch_size(_frontier_alt_30714, 1), ))
                    (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _frontier_use_dense_30719, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_84d87e7c533d4d6fb290d67b7117b774(_frontier_alt_30714, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_use_dense_30719, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, paths, unvisited, upd, frontier, finch_size(_frontier_alt_30714, 0), finch_size(_frontier_alt_30714, 1))
                else
                    _frontier_to_sparse_30725 = glam_release!(_frontier_to_sparse_30725, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_30673, 0), finch_size(_frontier_30673, 1), ))
                (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _frontier_use_dense_30719, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_15a70e14010d454c867efe3c81a980dc(_frontier_30673, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_alt_30714, _frontier_use_dense_30719, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, paths, unvisited, upd, frontier, finch_size(_frontier_30673, 0), finch_size(_frontier_30673, 1))
            end
        end
        _frontier_in_dense_30717 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _frontier_in_dense_30717, _frontier_use_dense_30719, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_530696a77a0f4ba6b1c6615de430c9f3(_frontier_use_dense_30719, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_in_dense_30717)
        if _frontier_use_dense_30719[]
            _frontier_use_dense_30719 = glam_release!(_frontier_use_dense_30719, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _frontier_in_dense_30717, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, ) = kernel_bb73f6bb97b6440bba192abe47583a1c(_frontier_alt_30714, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_in_dense_30717, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, nonempty, finch_size(_frontier_alt_30714, 0), finch_size(_frontier_alt_30714, 1))
        else
            _frontier_use_dense_30719 = glam_release!(_frontier_use_dense_30719, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _frontier_in_dense_30717, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, ) = kernel_ae8b8b02ec0b4e9e9a104cdfed31350b(frontier, __G_T_30704_stored_30710, __G_T_30704_stored_30774, __G_T_30704_stored_30788, __G_T_30704_stored_30808, __G_T_30704_stored_30826, __frontier_30673_alt_30758, __frontier_30673_in_dense_30761, _G_T_30704, _G_stored_30708, _G_stored_30765, _G_stored_30780, _G_stored_30797, _G_stored_30816, _frontier_30673, _frontier_alt_30714, _frontier_in_dense_30717, _unvisited_alt_30726, _unvisited_in_dense_30729, G, H, S, W, bc_update, d, paths, unvisited, upd, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_30673_alt_30758_nnz_count_30762 = glam_release!(___frontier_30673_alt_30758_nnz_count_30762, glam_args)
    __G_T_30704_stored_30710 = glam_release!(__G_T_30704_stored_30710, glam_args)
    __G_T_30704_stored_30774 = glam_release!(__G_T_30704_stored_30774, glam_args)
    __G_T_30704_stored_30788 = glam_release!(__G_T_30704_stored_30788, glam_args)
    __G_T_30704_stored_30808 = glam_release!(__G_T_30704_stored_30808, glam_args)
    __G_T_30704_stored_30826 = glam_release!(__G_T_30704_stored_30826, glam_args)
    __frontier_30673_alt_30758 = glam_release!(__frontier_30673_alt_30758, glam_args)
    __frontier_alt_30714_nnz_count_30718 = glam_release!(__frontier_alt_30714_nnz_count_30718, glam_args)
    _G_T_30704 = glam_release!(_G_T_30704, glam_args)
    _G_stored_30708 = glam_release!(_G_stored_30708, glam_args)
    _G_stored_30765 = glam_release!(_G_stored_30765, glam_args)
    _G_stored_30780 = glam_release!(_G_stored_30780, glam_args)
    _G_stored_30797 = glam_release!(_G_stored_30797, glam_args)
    _G_stored_30816 = glam_release!(_G_stored_30816, glam_args)
    _frontier_30673 = glam_release!(_frontier_30673, glam_args)
    _frontier_alt_30714 = glam_release!(_frontier_alt_30714, glam_args)
    _unvisited_alt_30726 = glam_release!(_unvisited_alt_30726, glam_args)
    _unvisited_nnz_count_30730 = glam_release!(_unvisited_nnz_count_30730, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_30717[]
        _frontier_in_dense_30717 = glam_release!(_frontier_in_dense_30717, glam_args)
    else
        _frontier_in_dense_30717 = glam_release!(_frontier_in_dense_30717, glam_args)
    end
    _unvisited_in_alt_30757 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_30673_in_dense_30761, _unvisited_in_alt_30757, G, H, S, W, bc_update, d, paths, upd, ) = kernel_29eccb1e91c64273a149fac3d2eafd11(_unvisited_in_dense_30729, __frontier_30673_in_dense_30761, G, H, S, W, bc_update, d, paths, upd, _unvisited_in_alt_30757)
    _unvisited_in_dense_30729 = glam_release!(_unvisited_in_dense_30729, glam_args)
    if _unvisited_in_alt_30757[]
        _unvisited_in_alt_30757 = glam_release!(_unvisited_in_alt_30757, glam_args)
    else
        _unvisited_in_alt_30757 = glam_release!(_unvisited_in_alt_30757, glam_args)
    end
    if __frontier_30673_in_dense_30761[]
        __frontier_30673_in_dense_30761 = glam_release!(__frontier_30673_in_dense_30761, glam_args)
    else
        __frontier_30673_in_dense_30761 = glam_release!(__frontier_30673_in_dense_30761, glam_args)
    end
    _condition_30696 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_30832 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_30833 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_condition_30696, _init_arg_30832, _init_arg_30833, G, H, S, W, bc_update, d, paths, upd, ) = kernel_ff2e8fc28dbc443caab9d981d12f8564(bc_update, d, W, G, H, S, paths, upd, _condition_30696, _init_arg_30832, _init_arg_30833, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _W_alt_30831 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30832[]) * Int(_init_arg_30833[]))), Int(_init_arg_30833[])), Int(_init_arg_30832[])))
    _init_arg_30832 = glam_release!(_init_arg_30832, glam_args)
    _init_arg_30833 = glam_release!(_init_arg_30833, glam_args)
    __W_alt_30831_nnz_count_30835 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_30831_nnz_count_30835 = glam_release!(__W_alt_30831_nnz_count_30835, glam_args)
    _W_in_dense_30834 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_30844 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_30845 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_W_alt_30831, _W_in_dense_30834, _condition_30696, _init_arg_30844, _init_arg_30845, G, H, S, W, bc_update, d, paths, upd, ) = kernel_fdabcef429ba4c3c8356dc5637ce9296(upd, _W_alt_30831, _condition_30696, G, H, S, W, bc_update, d, paths, _W_in_dense_30834, _init_arg_30844, _init_arg_30845)
    _upd_alt_30843 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30844[]) * Int(_init_arg_30845[]))), Int(_init_arg_30845[])), Int(_init_arg_30844[])))
    _init_arg_30844 = glam_release!(_init_arg_30844, glam_args)
    _init_arg_30845 = glam_release!(_init_arg_30845, glam_args)
    __upd_alt_30843_nnz_count_30847 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_30843_nnz_count_30847 = glam_release!(__upd_alt_30843_nnz_count_30847, glam_args)
    _upd_in_dense_30846 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_30831, _W_in_dense_30834, _condition_30696, _upd_alt_30843, _upd_in_dense_30846, G, H, S, W, bc_update, d, paths, upd, ) = kernel_f1dc55bc6a074b74b9b08c147bdb77f5(_W_alt_30831, _W_in_dense_30834, _condition_30696, _upd_alt_30843, G, H, S, W, bc_update, d, paths, upd, _upd_in_dense_30846)
    while _condition_30696[]
        _condition_30696 = glam_release!(_condition_30696, glam_args)
        _init_arg_30697 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _init_arg_30698 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_W_alt_30831, _init_arg_30697, _init_arg_30698, _upd_alt_30843, G, H, S, W, bc_update, d, paths, upd, ) = kernel_c27a32d2c196411eb3a5733545075a3b(H, _W_alt_30831, _upd_alt_30843, G, S, W, bc_update, d, paths, upd, _init_arg_30697, _init_arg_30698)
        _W_in_dense_30834 = glam_release!(_W_in_dense_30834, glam_args)
        _upd_in_dense_30846 = glam_release!(_upd_in_dense_30846, glam_args)
        _H_slice_30671 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_init_arg_30698[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30697[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_init_arg_30697[])))
        _init_arg_30697 = glam_release!(_init_arg_30697, glam_args)
        _init_arg_30698 = glam_release!(_init_arg_30698, glam_args)
        _init_arg_30699 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_H_slice_30671, _W_alt_30831, _upd_alt_30843, G, H, S, W, bc_update, d, paths, upd, ) = kernel_506c7c3e7a3b4b02a4c2350e530e6bb1(d, _H_slice_30671, H, _W_alt_30831, _upd_alt_30843, G, S, W, bc_update, paths, upd, _init_arg_30699, finch_size(H, 1), finch_size(H, 2))
        _init_arg_30699 = glam_release!(_init_arg_30699, glam_args)
        __H_slice_30671_stored_30837 = glam_dimension_size(_H_slice_30671, 0)
        __H_slice_30671_stored_30838 = glam_dimension_size(_H_slice_30671, 1)
        _W_est_30839 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _W_use_dense_30836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_slice_30671, _W_alt_30831, _W_use_dense_30836, _upd_alt_30843, G, H, S, W, bc_update, d, paths, upd, ) = kernel_c4b4baa6b82e45529bbaff141bcef8b4(__H_slice_30671_stored_30837, __H_slice_30671_stored_30838, _W_alt_30831, _H_slice_30671, _upd_alt_30843, G, H, S, W, bc_update, d, paths, upd, _W_est_30839, _W_use_dense_30836)
        __H_slice_30671_stored_30837 = glam_release!(__H_slice_30671_stored_30837, glam_args)
        __H_slice_30671_stored_30838 = glam_release!(__H_slice_30671_stored_30838, glam_args)
        _W_est_30839 = glam_release!(_W_est_30839, glam_args)
        if _W_use_dense_30836[]
            _W_alt_30831 = glam_release!(_W_alt_30831, glam_args)
            _W_alt_30831 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_H_slice_30671, 0), finch_size(_H_slice_30671, 1), ))
            __W_alt_30831_nnz_count_30835 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_W_alt_30831, _upd_alt_30843, G, H, S, W, bc_update, d, paths, upd, __W_alt_30831_nnz_count_30835, ) = kernel_0c4cefe136074fb29ddaea51b928d8f7(_H_slice_30671, bc_update, paths, _upd_alt_30843, G, H, S, W, d, upd, _W_alt_30831, __W_alt_30831_nnz_count_30835, finch_size(_H_slice_30671, 0), finch_size(_H_slice_30671, 1))
            _H_slice_30671 = glam_release!(_H_slice_30671, glam_args)
            _W_use_dense_30836 = glam_release!(_W_use_dense_30836, glam_args)
            __W_alt_30831_stored_30840 = glam_nnz(_W_alt_30831, __W_alt_30831_nnz_count_30835, 0)
            __W_alt_30831_stored_30841 = glam_nnz(_W_alt_30831, __W_alt_30831_nnz_count_30835, 1)
            __W_alt_30831_nnz_count_30835 = glam_release!(__W_alt_30831_nnz_count_30835, glam_args)
            _W_use_dense_30836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_30842 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_30831, _W_to_sparse_30842, _W_use_dense_30836, _upd_alt_30843, G, H, S, W, bc_update, d, paths, upd, ) = kernel_298b941c552b4d398b2a8834528fe550(__W_alt_30831_stored_30840, __W_alt_30831_stored_30841, _W_alt_30831, _upd_alt_30843, G, H, S, W, bc_update, d, paths, upd, _W_use_dense_30836, _W_to_sparse_30842)
            __W_alt_30831_stored_30840 = glam_release!(__W_alt_30831_stored_30840, glam_args)
            __W_alt_30831_stored_30841 = glam_release!(__W_alt_30831_stored_30841, glam_args)
            if _W_to_sparse_30842[]
                _W_to_sparse_30842 = glam_release!(_W_to_sparse_30842, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_W_alt_30831, 0), finch_size(_W_alt_30831, 1), ))
                (_W_alt_30831, _W_use_dense_30836, _upd_alt_30843, G, H, S, W, bc_update, d, paths, upd, ) = kernel_c01c166496964cc98deedd8aa0228181(_W_alt_30831, _W_use_dense_30836, _upd_alt_30843, G, H, S, bc_update, d, paths, upd, W, finch_size(_W_alt_30831, 0), finch_size(_W_alt_30831, 1))
            else
                _W_to_sparse_30842 = glam_release!(_W_to_sparse_30842, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_H_slice_30671, 0), finch_size(_H_slice_30671, 1), ))
            (_W_alt_30831, _W_use_dense_30836, _upd_alt_30843, G, H, S, W, bc_update, d, paths, upd, ) = kernel_0012fcbb2b4b4fc9bdbdccfa7e5611a1(_H_slice_30671, bc_update, paths, _W_alt_30831, _W_use_dense_30836, _upd_alt_30843, G, H, S, d, upd, W, finch_size(_H_slice_30671, 0), finch_size(_H_slice_30671, 1))
            _H_slice_30671 = glam_release!(_H_slice_30671, glam_args)
        end
        _W_in_dense_30834 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_30700 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _init_arg_30701 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_W_alt_30831, _W_in_dense_30834, _W_use_dense_30836, _init_arg_30700, _init_arg_30701, _upd_alt_30843, G, H, S, W, bc_update, d, paths, upd, ) = kernel_e1c7a214927342a0b59ee0456677a636(_W_use_dense_30836, H, _W_alt_30831, _upd_alt_30843, G, S, W, bc_update, d, paths, upd, _W_in_dense_30834, _init_arg_30700, _init_arg_30701)
        _H_slice_30672 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_init_arg_30701[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30700[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_init_arg_30700[])))
        _init_arg_30700 = glam_release!(_init_arg_30700, glam_args)
        _init_arg_30701 = glam_release!(_init_arg_30701, glam_args)
        _init_arg_30702 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_H_slice_30672, _W_alt_30831, _W_in_dense_30834, _W_use_dense_30836, _upd_alt_30843, G, H, S, W, bc_update, d, paths, upd, ) = kernel_e383492f296744189b567b519111475a(d, _H_slice_30672, H, _W_alt_30831, _W_in_dense_30834, _W_use_dense_30836, _upd_alt_30843, G, S, W, bc_update, paths, upd, _init_arg_30702, finch_size(H, 1), finch_size(H, 2))
        _init_arg_30702 = glam_release!(_init_arg_30702, glam_args)
        if _W_use_dense_30836[]
            _W_use_dense_30836 = glam_release!(_W_use_dense_30836, glam_args)
            __H_slice_30672_stored_30849 = glam_dimension_size(_H_slice_30672, 0)
            __H_slice_30672_stored_30850 = glam_dimension_size(_H_slice_30672, 1)
            _upd_est_30851 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _upd_use_dense_30848 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_30672, _W_alt_30831, _W_in_dense_30834, _upd_alt_30843, _upd_use_dense_30848, G, H, S, W, bc_update, d, paths, upd, ) = kernel_2513f6d4819444aeabec5e797f43720e(__H_slice_30672_stored_30849, __H_slice_30672_stored_30850, _upd_alt_30843, _H_slice_30672, _W_alt_30831, _W_in_dense_30834, G, H, S, W, bc_update, d, paths, upd, _upd_est_30851, _upd_use_dense_30848)
            __H_slice_30672_stored_30849 = glam_release!(__H_slice_30672_stored_30849, glam_args)
            __H_slice_30672_stored_30850 = glam_release!(__H_slice_30672_stored_30850, glam_args)
            _upd_est_30851 = glam_release!(_upd_est_30851, glam_args)
            if _upd_use_dense_30848[]
                _upd_alt_30843 = glam_release!(_upd_alt_30843, glam_args)
                _upd_alt_30843 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_H_slice_30672, 0), finch_size(_H_slice_30672, 1), ))
                __upd_alt_30843_nnz_count_30847 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (_W_alt_30831, _W_in_dense_30834, _upd_alt_30843, G, H, S, W, bc_update, d, paths, upd, __upd_alt_30843_nnz_count_30847, ) = kernel_d0a464fed99a430aa6d4df9d13e5e8a9(_H_slice_30672, G, _W_alt_30831, _W_in_dense_30834, H, S, W, bc_update, d, paths, upd, _upd_alt_30843, __upd_alt_30843_nnz_count_30847, finch_size(_H_slice_30672, 0), finch_size(_H_slice_30672, 1), finch_size(G, 1))
                _H_slice_30672 = glam_release!(_H_slice_30672, glam_args)
                _upd_use_dense_30848 = glam_release!(_upd_use_dense_30848, glam_args)
                __upd_alt_30843_stored_30852 = glam_nnz(_upd_alt_30843, __upd_alt_30843_nnz_count_30847, 0)
                __upd_alt_30843_stored_30853 = glam_nnz(_upd_alt_30843, __upd_alt_30843_nnz_count_30847, 1)
                __upd_alt_30843_nnz_count_30847 = glam_release!(__upd_alt_30843_nnz_count_30847, glam_args)
                _upd_use_dense_30848 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_30854 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_30831, _W_in_dense_30834, _upd_alt_30843, _upd_to_sparse_30854, _upd_use_dense_30848, G, H, S, W, bc_update, d, paths, upd, ) = kernel_492cd52f4da948b4a8bdc96640dfb60d(__upd_alt_30843_stored_30852, __upd_alt_30843_stored_30853, _upd_alt_30843, _W_alt_30831, _W_in_dense_30834, G, H, S, W, bc_update, d, paths, upd, _upd_use_dense_30848, _upd_to_sparse_30854)
                __upd_alt_30843_stored_30852 = glam_release!(__upd_alt_30843_stored_30852, glam_args)
                __upd_alt_30843_stored_30853 = glam_release!(__upd_alt_30843_stored_30853, glam_args)
                if _upd_to_sparse_30854[]
                    _upd_to_sparse_30854 = glam_release!(_upd_to_sparse_30854, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_upd_alt_30843, 0), finch_size(_upd_alt_30843, 1), ))
                    (_W_alt_30831, _W_in_dense_30834, _upd_alt_30843, _upd_use_dense_30848, G, H, S, W, bc_update, d, paths, upd, ) = kernel_f974fe7ef3534c828d95fbfced936d2c(_upd_alt_30843, _W_alt_30831, _W_in_dense_30834, _upd_use_dense_30848, G, H, S, W, bc_update, d, paths, upd, finch_size(_upd_alt_30843, 0), finch_size(_upd_alt_30843, 1))
                else
                    _upd_to_sparse_30854 = glam_release!(_upd_to_sparse_30854, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_H_slice_30672, 0), finch_size(_H_slice_30672, 1), ))
                (_W_alt_30831, _W_in_dense_30834, _upd_alt_30843, _upd_use_dense_30848, G, H, S, W, bc_update, d, paths, upd, ) = kernel_89b15656462b4416815bad246a67e496(_H_slice_30672, G, _W_alt_30831, _W_in_dense_30834, _upd_alt_30843, _upd_use_dense_30848, H, S, W, bc_update, d, paths, upd, finch_size(_H_slice_30672, 0), finch_size(_H_slice_30672, 1), finch_size(G, 1))
                _H_slice_30672 = glam_release!(_H_slice_30672, glam_args)
            end
            _upd_in_dense_30846 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_30831, _W_in_dense_30834, _upd_alt_30843, _upd_in_dense_30846, G, H, S, W, bc_update, d, paths, upd, ) = kernel_d4752e64ef4640fd83077bf6770014e2(_upd_use_dense_30848, _W_alt_30831, _W_in_dense_30834, _upd_alt_30843, G, H, S, W, bc_update, d, paths, upd, _upd_in_dense_30846)
            _upd_use_dense_30848 = glam_release!(_upd_use_dense_30848, glam_args)
        else
            _W_use_dense_30836 = glam_release!(_W_use_dense_30836, glam_args)
            __H_slice_30672_stored_30856 = glam_dimension_size(_H_slice_30672, 0)
            __H_slice_30672_stored_30857 = glam_dimension_size(_H_slice_30672, 1)
            _upd_est_30858 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _upd_use_dense_30855 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_30672, _W_alt_30831, _W_in_dense_30834, _upd_alt_30843, _upd_use_dense_30855, G, H, S, W, bc_update, d, paths, upd, ) = kernel_2513f6d4819444aeabec5e797f43720e(__H_slice_30672_stored_30856, __H_slice_30672_stored_30857, _upd_alt_30843, _H_slice_30672, _W_alt_30831, _W_in_dense_30834, G, H, S, W, bc_update, d, paths, upd, _upd_est_30858, _upd_use_dense_30855)
            __H_slice_30672_stored_30856 = glam_release!(__H_slice_30672_stored_30856, glam_args)
            __H_slice_30672_stored_30857 = glam_release!(__H_slice_30672_stored_30857, glam_args)
            _upd_est_30858 = glam_release!(_upd_est_30858, glam_args)
            if _upd_use_dense_30855[]
                _upd_alt_30843 = glam_release!(_upd_alt_30843, glam_args)
                _upd_alt_30843 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_H_slice_30672, 0), finch_size(_H_slice_30672, 1), ))
                __upd_alt_30843_nnz_count_30847 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (_W_alt_30831, _W_in_dense_30834, _upd_alt_30843, G, H, S, W, bc_update, d, paths, upd, __upd_alt_30843_nnz_count_30847, ) = kernel_31efe34442fa422cbe1f96d77d98fb5a(_H_slice_30672, G, W, _W_alt_30831, _W_in_dense_30834, H, S, bc_update, d, paths, upd, _upd_alt_30843, __upd_alt_30843_nnz_count_30847, finch_size(_H_slice_30672, 0), finch_size(_H_slice_30672, 1), finch_size(G, 1))
                _H_slice_30672 = glam_release!(_H_slice_30672, glam_args)
                _upd_use_dense_30855 = glam_release!(_upd_use_dense_30855, glam_args)
                __upd_alt_30843_stored_30859 = glam_nnz(_upd_alt_30843, __upd_alt_30843_nnz_count_30847, 0)
                __upd_alt_30843_stored_30860 = glam_nnz(_upd_alt_30843, __upd_alt_30843_nnz_count_30847, 1)
                __upd_alt_30843_nnz_count_30847 = glam_release!(__upd_alt_30843_nnz_count_30847, glam_args)
                _upd_use_dense_30855 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_30861 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_30831, _W_in_dense_30834, _upd_alt_30843, _upd_to_sparse_30861, _upd_use_dense_30855, G, H, S, W, bc_update, d, paths, upd, ) = kernel_492cd52f4da948b4a8bdc96640dfb60d(__upd_alt_30843_stored_30859, __upd_alt_30843_stored_30860, _upd_alt_30843, _W_alt_30831, _W_in_dense_30834, G, H, S, W, bc_update, d, paths, upd, _upd_use_dense_30855, _upd_to_sparse_30861)
                __upd_alt_30843_stored_30859 = glam_release!(__upd_alt_30843_stored_30859, glam_args)
                __upd_alt_30843_stored_30860 = glam_release!(__upd_alt_30843_stored_30860, glam_args)
                if _upd_to_sparse_30861[]
                    _upd_to_sparse_30861 = glam_release!(_upd_to_sparse_30861, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_upd_alt_30843, 0), finch_size(_upd_alt_30843, 1), ))
                    (_W_alt_30831, _W_in_dense_30834, _upd_alt_30843, _upd_use_dense_30855, G, H, S, W, bc_update, d, paths, upd, ) = kernel_f974fe7ef3534c828d95fbfced936d2c(_upd_alt_30843, _W_alt_30831, _W_in_dense_30834, _upd_use_dense_30855, G, H, S, W, bc_update, d, paths, upd, finch_size(_upd_alt_30843, 0), finch_size(_upd_alt_30843, 1))
                else
                    _upd_to_sparse_30861 = glam_release!(_upd_to_sparse_30861, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_H_slice_30672, 0), finch_size(_H_slice_30672, 1), ))
                (_W_alt_30831, _W_in_dense_30834, _upd_alt_30843, _upd_use_dense_30855, G, H, S, W, bc_update, d, paths, upd, ) = kernel_88fc5d398c584d9082b33797c52071dc(_H_slice_30672, G, W, _W_alt_30831, _W_in_dense_30834, _upd_alt_30843, _upd_use_dense_30855, H, S, bc_update, d, paths, upd, finch_size(_H_slice_30672, 0), finch_size(_H_slice_30672, 1), finch_size(G, 1))
                _H_slice_30672 = glam_release!(_H_slice_30672, glam_args)
            end
            _upd_in_dense_30846 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_30831, _W_in_dense_30834, _upd_alt_30843, _upd_in_dense_30846, G, H, S, W, bc_update, d, paths, upd, ) = kernel_d4752e64ef4640fd83077bf6770014e2(_upd_use_dense_30855, _W_alt_30831, _W_in_dense_30834, _upd_alt_30843, G, H, S, W, bc_update, d, paths, upd, _upd_in_dense_30846)
            _upd_use_dense_30855 = glam_release!(_upd_use_dense_30855, glam_args)
        end
        if _upd_in_dense_30846[]
            (_W_alt_30831, _W_in_dense_30834, _upd_alt_30843, _upd_in_dense_30846, G, H, S, W, bc_update, d, paths, upd, ) = kernel_ac5f8dc8392042b29f7641e2c9573441(bc_update, _upd_alt_30843, paths, _W_alt_30831, _W_in_dense_30834, _upd_in_dense_30846, G, H, S, W, d, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_30831, _W_in_dense_30834, _upd_alt_30843, _upd_in_dense_30846, G, H, S, W, bc_update, d, paths, upd, ) = kernel_28dd01f9f7f04bc7a5cb998f8c1969b8(bc_update, upd, paths, _W_alt_30831, _W_in_dense_30834, _upd_alt_30843, _upd_in_dense_30846, G, H, S, W, d, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_30675 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_30696 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_30831, _W_in_dense_30834, _condition_30696, _upd_alt_30843, _upd_in_dense_30846, G, H, S, W, bc_update, d, paths, upd, ) = kernel_0720a7b1416b43cfa8a77c6a956cad17(d, _W_alt_30831, _W_in_dense_30834, _upd_alt_30843, _upd_in_dense_30846, G, H, S, W, bc_update, paths, upd, _d_30675, _condition_30696)
    end
    _condition_30696 = glam_release!(_condition_30696, glam_args)
    _W_alt_30831 = glam_release!(_W_alt_30831, glam_args)
    _upd_alt_30843 = glam_release!(_upd_alt_30843, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_30834[]
        _W_in_dense_30834 = glam_release!(_W_in_dense_30834, glam_args)
    else
        _W_in_dense_30834 = glam_release!(_W_in_dense_30834, glam_args)
    end
    if _upd_in_dense_30846[]
        _upd_in_dense_30846 = glam_release!(_upd_in_dense_30846, glam_args)
    else
        _upd_in_dense_30846 = glam_release!(_upd_in_dense_30846, glam_args)
    end
    ns = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    centrality = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(bc_update, 1), ))
    _centrality_30674 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(bc_update, 1), ))
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_b8839648bd2848d79192fcd4803f6e57(S, bc_update, ns, centrality, _centrality_30674, finch_size(bc_update, 0), finch_size(bc_update, 1))
    bc_update = glam_release!(bc_update, glam_args)
    ns = glam_release!(ns, glam_args)
    return (centrality, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = betweenness(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
