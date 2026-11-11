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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#24331 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#24332 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#24331, #init_arg#24332, G, S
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24333 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#24334 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#24335 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#24333, #init_arg#24334, #init_arg#24335, G, S, paths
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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24336 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#24337 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#24336, #init_arg#24337, G, H, S, paths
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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #init_arg#24338 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#24339 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#24338, #init_arg#24339, G, H, S, paths, unvisited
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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #init_arg#24340 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#24341 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#24340, #init_arg#24341, G, H, S, bc_update, paths, unvisited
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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #init_arg#24342 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#24343 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#24342, #init_arg#24343, G, H, S, W, bc_update, paths, unvisited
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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#24345 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#24346 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_count#24373 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#24345, #init_arg#24346, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, #unvisited_nnz_count#24373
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24358 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#24359 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#24326, #init_arg#24358, #init_arg#24359, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_d0b4fb756ef34e80a7465de8d84a3e91_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := finch_size(v0,0)
        v13[] := finch_size(v0,1)
        return v1,v12,v13,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11
    end
end)

function kernel_d0b4fb756ef34e80a7465de8d84a3e91(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_d0b4fb756ef34e80a7465de8d84a3e91_scalars(v0, v1, v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x, glam_results)
end

# block kernel 8
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24360 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#24370 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#24371 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#24326, #frontier_alt#24357, #frontier_in_dense#24360, #init_arg#24370, #init_arg#24371, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_6e8e9c39037548579678f10fe678e6e0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13[] := false
        v14[] := finch_size(v0,0)
        v15[] := finch_size(v0,1)
        return v1,v2,v13,v14,v15,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12
    end
end)

function kernel_6e8e9c39037548579678f10fe678e6e0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_6e8e9c39037548579678f10fe678e6e0_scalars(v0, v1, v2, v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x, glam_results)
end

# block kernel 9
# arguments: #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24360 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#24402 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#24403 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#24326, #frontier_alt#24357, #frontier_in_dense#24360, #init_arg#24402, #init_arg#24403, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_bcc657de2d974db68087d46a29bd63ff_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15[] := true
        v16[] := finch_size(v0,0)
        v17[] := finch_size(v0,1)
        return v0,v1,v2,v16,v17,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_bcc657de2d974db68087d46a29bd63ff(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_results = kernel_bcc657de2d974db68087d46a29bd63ff_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11, v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 10
# arguments: ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24360 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_in_dense#24404, #frontier#24326, #frontier_alt#24357, #frontier_in_dense#24360, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_8832bdbd777342d6be59754fbec4b072_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := false
        return v0,v17,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_8832bdbd777342d6be59754fbec4b072(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_8832bdbd777342d6be59754fbec4b072_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, v14, v15, v16, glam_s_v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 11
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24360 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #frontier_in_dense#24360, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
    Finch.@finch_kernel function kernel_46cb96d6538d4f2d966ab9a1492349e3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18,v19
    end
end)

function kernel_46cb96d6538d4f2d966ab9a1492349e3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_46cb96d6538d4f2d966ab9a1492349e3_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 12
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24348 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_b2e0e7c9bf6f435ba8edda81512e4584_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v23,v24)
        v19[] := (v0[] - 1)
        for v47 = 1:v23
            for v48 = 1:v24
                let v49 = v2[v48,v47]
                    if !isequal((v49 > 0.0),false)
                        v1[v48,v47,identity(v19[] + 1)] <<Finch.initwrite(false)>>= (v49 > 0.0)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v2,v9,v10,v11,v1,v12,v13,v14,v0,v15,v16,v17,v18
    end
end)

function kernel_b2e0e7c9bf6f435ba8edda81512e4584(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v23, v24)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_b2e0e7c9bf6f435ba8edda81512e4584_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, v13, v14, v15, v16, v17, v18, glam_s_v19, v23, v24)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 13
# arguments: #unvisited_stored#24375 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#24377 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#24374 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_use_dense#24374, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_657e76522c174399aae0c169a0fc03af_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min((v0[] * v1[]),(finch_size(v2,0) * finch_size(v2,1)))
        v21[] := (v20[] > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v4,v5,v6,v7,v8,v9,v10,v21,v11,v12,v13,v14,v15,v16,v17,v18,v2,v19
    end
end)

function kernel_657e76522c174399aae0c169a0fc03af(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_657e76522c174399aae0c169a0fc03af_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12, v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, glam_s_v21)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 14
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#24373 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#25231 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, #unvisited_nnz_count#24373
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_ca23540a65984284bf8bc33a1d18468b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= 0
        for v47 = 1:v20
            for v48 = 1:v21
                let v49 = v1[v48,v47]
                    v0[v48,v47] += v49
                    v19[] += Finch.and(v2[v48,v47],!(isequal(v49,0.0)))
                end
            end
        end
        v18[] += -(v19[])
        for v50 = 1:v20
            for v51 = 1:v21
                v2[v51,v50] &= isequal(v1[v51,v50],0.0)
            end
        end
        return v3,v4,v5,v6,v7,v8,v1,v9,v10,v11,v12,v13,v14,v15,v16,v0,v2,v17,v18
    end
end)

function kernel_ca23540a65984284bf8bc33a1d18468b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_ca23540a65984284bf8bc33a1d18468b_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12, v13, v14, glam_s_v15, v16, v17, glam_s_v18, glam_s_v19, v20, v21)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 15
# arguments: #unvisited_stored#24378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24374 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#24380 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_to_sparse#24380, #unvisited_use_dense#24374, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Scalar{false, Bool}(false)
        v21 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_473850ecd19c47d4aa6cbaa864e599ac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= !(v20[])
        return v3,v4,v5,v6,v7,v8,v9,v10,v21,v20,v11,v12,v13,v14,v15,v16,v17,v18,v2,v19
    end
end)

function kernel_473850ecd19c47d4aa6cbaa864e599ac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_473850ecd19c47d4aa6cbaa864e599ac_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12, v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, glam_s_v21)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 16
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24374 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_use_dense#24374, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_8592fe6244374d5b85002da553b41354_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= false
        for v46 = 1:v19
            for v47 = 1:v20
                let v48 = v0[v47,v46]
                    if !isequal(v48,false)
                        v18[v47,v46] <<Finch.initwrite(false)>>= v48
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0,v17
    end
end)

function kernel_8592fe6244374d5b85002da553b41354(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_8592fe6244374d5b85002da553b41354_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, v12, v13, glam_s_v14, v15, v16, v17, v18, v19, v20)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 17
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24374 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_use_dense#24374, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_5913e8349c32420aaa58b72ebe63aff4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= false
        for v46 = 1:v19
            for v47 = 1:v20
                let v48 = v2[v47,v46]
                    let v49 = v1[v47,v46]
                        v0[v47,v46] += v49
                        if !isequal(Finch.and(v48,isequal(v49,0.0)),false)
                            v18[v47,v46] <<Finch.initwrite(false)>>= Finch.and(v48,isequal(v49,0.0))
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v1,v18,v9,v10,v11,v12,v13,v14,v15,v16,v0,v2,v17
    end
end)

function kernel_5913e8349c32420aaa58b72ebe63aff4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_5913e8349c32420aaa58b72ebe63aff4_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, v11, v12, v13, v14, glam_s_v15, v16, v17, v18, v19, v20)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 18
# arguments: ##unvisited_alt#24369_stored#24381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24369_stored#24382 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#24383 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#24374 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_use_dense#24374, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_657e76522c174399aae0c169a0fc03af

# block kernel 19
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#24373 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, #unvisited_nnz_count#24373
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_86eb3ae766014ce9aac66e19f7bb6183_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= false
        v18 .= 0
        for v46 = 1:v19
            for v47 = 1:v20
                let v48 = v2[v47,v46]
                    let v49 = v1[v47,v46]
                        v0[v47,v46] += v49
                        v17[v47,v46] <<Finch.initwrite(false)>>= Finch.and(v48,isequal(v49,0.0))
                        v18[] += !isequal(Finch.and(v48,isequal(v49,0.0)),false)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v1,v2,v9,v10,v11,v12,v13,v14,v15,v0,v17,v16,v18
    end
end)

function kernel_86eb3ae766014ce9aac66e19f7bb6183(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_results = kernel_86eb3ae766014ce9aac66e19f7bb6183_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12, v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 20
# arguments: #unvisited_stored#24384 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24385 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24374 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#24386 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_to_sparse#24386, #unvisited_use_dense#24374, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_473850ecd19c47d4aa6cbaa864e599ac

# block kernel 21
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24374 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_use_dense#24374, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_8592fe6244374d5b85002da553b41354

# block kernel 22
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24374 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_use_dense#24374, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_d9eeff0a24174491b9b47b1048e2cac5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v46 = 1:v19
            for v47 = 1:v20
                let v48 = v1[v47,v46]
                    v0[v47,v46] += v48
                    v2[v47,v46] &= isequal(v48,0.0)
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v1,v2,v9,v10,v11,v12,v13,v14,v15,v16,v0,v17,v18
    end
end)

function kernel_d9eeff0a24174491b9b47b1048e2cac5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_d9eeff0a24174491b9b47b1048e2cac5_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, v11, v12, v13, v14, glam_s_v15, v16, v17, v18, v19, v20)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 23
# arguments: #unvisited_use_dense#24374 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, #unvisited_use_dense#24374, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d6c424ce3eca4e53a7d62129b04a251f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v19,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_d6c424ce3eca4e53a7d62129b04a251f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_d6c424ce3eca4e53a7d62129b04a251f_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11, v12, v13, glam_s_v14, v15, v16, v17, v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v14 ? v14 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 24
# arguments: #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_stored#24407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24409 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_est#24410 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24326_use_dense#24406 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_use_dense#24406, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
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
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_78ff0f12e9114433931bb07761777d62_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min(((max(min(finch_size(v0,0),v1[]),1) * max(min(finch_size(v0,1),finch_size(v2,0)),1)) * max(min(v3[],v4[]),1)),(finch_size(v5,0) * finch_size(v5,1)))
        v22[] := (v21[] > (0.04 * (finch_size(v5,0) * finch_size(v5,1))))
        return v5,v22,v3,v6,v7,v8,v9,v0,v10,v11,v2,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

function kernel_78ff0f12e9114433931bb07761777d62(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v21 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_results = kernel_78ff0f12e9114433931bb07761777d62_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v16 ? v16 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 25
# arguments: #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24326_alt#24401_nnz_count#24405 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ###frontier#24326_alt#24401_nnz_count#24405
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_e9399dbb6ff14803b61cb8d12ce0bafb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v18 .= 0.0
        for v47 = 1:v20
            for v48 = 1:v21
                let v49 = v0[v48,v47]
                    if !isequal(v49,0.0)
                        for v50 = 1:v23
                            v18[v50,v47] += ((v49 * v1[v50,v48]) * v2[v50,v47])
                        end
                    end
                end
            end
        end
        v19 .= 0
        for v51 = 1:v20
            for v52 = 1:v23
                v19[] += !isequal(v18[v52,v51],0.0)
            end
        end
        return v18,v3,v4,v5,v6,v7,v0,v8,v9,v1,v10,v11,v12,v13,v14,v15,v16,v2,v17,v19
    end
end)

function kernel_e9399dbb6ff14803b61cb8d12ce0bafb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_e9399dbb6ff14803b61cb8d12ce0bafb_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, v15, v16, v17, v18, glam_s_v19, v20, v21, v23)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 26
# arguments: ###frontier#24326_alt#24401_stored#24411 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24326_alt#24401_stored#24412 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_use_dense#24406 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24326_to_sparse#24413 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_to_sparse#24413, ##frontier#24326_use_dense#24406, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Scalar{false, Bool}(false)
        v22 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_9043c0e876754693b4a54b7b4a057cd5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= !(v21[])
        return v2,v22,v21,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

function kernel_9043c0e876754693b4a54b7b4a057cd5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_results = kernel_9043c0e876754693b4a54b7b4a057cd5_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v16 ? v16 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 27
# arguments: ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_use_dense#24406 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_use_dense#24406, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_b8f748a1d20c4d8cac078fe09410e08c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= 0.0
        for v47 = 1:v20
            for v48 = 1:v21
                let v49 = v0[v48,v47]
                    if !isequal(v49,0.0)
                        v19[v48,v47] <<Finch.initwrite(0.0)>>= v49
                    end
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v19,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_b8f748a1d20c4d8cac078fe09410e08c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_b8f748a1d20c4d8cac078fe09410e08c_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, v12, v13, glam_s_v14, v15, v16, v17, v18, v19, v20, v21)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 28
# arguments: #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_use_dense#24406 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_use_dense#24406, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_2bdc944ccf9542a5969e64d0209eb139_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v19 .= 0.0
        for v47 = 1:v20
            for v48 = 1:v21
                let v49 = v0[v48,v47]
                    if !isequal(v49,0.0)
                        for v50 = 1:v23
                            let v51 = v2[v50,v47]
                                let v52 = v1[v50,v48]
                                    if !isequal(((v49 * v52) * v51),0.0)
                                        v19[v50,v47] += ((v49 * v52) * v51)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v19,v0,v9,v10,v1,v11,v12,v13,v14,v15,v16,v17,v2,v18
    end
end)

function kernel_2bdc944ccf9542a5969e64d0209eb139(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_2bdc944ccf9542a5969e64d0209eb139_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, v16, v17, v18, v19, v20, v21, v23)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 29
# arguments: ##frontier#24326_use_dense#24406 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_in_dense#24404, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_331261820b544fc786b3d17c5f24f93e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= v0[]
        return v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_331261820b544fc786b3d17c5f24f93e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_331261820b544fc786b3d17c5f24f93e_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 30
# arguments: #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24369_stored#24416 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_est#24417 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24326_use_dense#24414 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_use_dense#24414, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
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
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_5f297ad957f0426180dcf6ed9a08afe6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min(((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v0,1),finch_size(v2,0)),1)) * max(min(v3[],v4[]),1)),(finch_size(v5,0) * finch_size(v5,1)))
        v21[] := (v20[] > (0.04 * (finch_size(v5,0) * finch_size(v5,1))))
        return v5,v21,v6,v3,v7,v8,v9,v0,v1,v10,v2,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_5f297ad957f0426180dcf6ed9a08afe6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_5f297ad957f0426180dcf6ed9a08afe6_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, glam_s_v21)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 31
# arguments: #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24326_alt#24401_nnz_count#24405 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ###frontier#24326_alt#24401_nnz_count#24405
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_640dbc94710d4259a1a82a9168f32e12_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v18 .= 0.0
        for v47 = 1:v20
            for v48 = 1:v21
                let v49 = v0[v48,v47]
                    if !isequal(v49,0.0)
                        for v50 = 1:v23
                            v18[v50,v47] += ((v49 * v1[v50,v48]) * v2[Finch.follow(v50),v47])
                        end
                    end
                end
            end
        end
        v19 .= 0
        for v51 = 1:v20
            for v52 = 1:v23
                v19[] += !isequal(v18[v52,v51],0.0)
            end
        end
        return v18,v3,v4,v5,v6,v7,v0,v2,v8,v1,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19
    end
end)

function kernel_640dbc94710d4259a1a82a9168f32e12(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_640dbc94710d4259a1a82a9168f32e12_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, v15, v16, v17, v18, glam_s_v19, v20, v21, v23)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 32
# arguments: ###frontier#24326_alt#24401_stored#24418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24326_alt#24401_stored#24419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_use_dense#24414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24326_to_sparse#24420 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_to_sparse#24420, ##frontier#24326_use_dense#24414, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_9043c0e876754693b4a54b7b4a057cd5

# block kernel 33
# arguments: ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_use_dense#24414 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_use_dense#24414, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_b8f748a1d20c4d8cac078fe09410e08c

# block kernel 34
# arguments: #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_use_dense#24414 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_use_dense#24414, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_198a0ed254834162999040212ddf9bbf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v19 .= 0.0
        for v47 = 1:v20
            for v48 = 1:v21
                let v49 = v0[v48,v47]
                    if !isequal(v49,0.0)
                        for v50 = 1:v23
                            let v51 = v2[Finch.follow(v50),v47]
                                let v52 = v1[v50,v48]
                                    if !isequal(((v49 * v52) * v51),0.0)
                                        v19[v50,v47] += ((v49 * v52) * v51)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v19,v0,v2,v9,v1,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_198a0ed254834162999040212ddf9bbf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_198a0ed254834162999040212ddf9bbf_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 35
# arguments: ##frontier#24326_use_dense#24414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_in_dense#24404, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_331261820b544fc786b3d17c5f24f93e

# block kernel 36
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24348 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_fd701c9274e242228c3adfc2712def85_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v23,v24)
        v19[] := (v0[] - 1)
        for v47 = 1:v23
            for v48 = 1:v24
                let v49 = v2[v48,v47]
                    if !isequal((v49 > 0.0),false)
                        v1[v48,v47,identity(v19[] + 1)] <<Finch.initwrite(false)>>= (v49 > 0.0)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v13,v14,v15,v0,v2,v16,v17,v18
    end
end)

function kernel_fd701c9274e242228c3adfc2712def85(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v23, v24)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_fd701c9274e242228c3adfc2712def85_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, v13, v14, v15, v16, v17, v18, glam_s_v19, v23, v24)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 37
# arguments: #unvisited_stored#24388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24389 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#24390 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#24387 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_use_dense#24387, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_657e76522c174399aae0c169a0fc03af

# block kernel 38
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#24373 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#26847 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, #unvisited_nnz_count#24373
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_a75a7d7d32b24d9e93e9fe38972e2995_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= 0
        for v47 = 1:v20
            for v48 = 1:v21
                let v49 = v1[v48,v47]
                    v0[v48,v47] += v49
                    v19[] += Finch.and(v2[v48,v47],!(isequal(v49,0.0)))
                end
            end
        end
        v18[] += -(v19[])
        for v50 = 1:v20
            for v51 = 1:v21
                v2[v51,v50] &= isequal(v1[v51,v50],0.0)
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v1,v0,v2,v17,v18
    end
end)

function kernel_a75a7d7d32b24d9e93e9fe38972e2995(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_a75a7d7d32b24d9e93e9fe38972e2995_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12, v13, v14, v15, glam_s_v16, v17, glam_s_v18, glam_s_v19, v20, v21)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 39
# arguments: #unvisited_stored#24391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24392 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24387 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#24393 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_to_sparse#24393, #unvisited_use_dense#24387, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_473850ecd19c47d4aa6cbaa864e599ac

# block kernel 40
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24387 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_use_dense#24387, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_8592fe6244374d5b85002da553b41354

# block kernel 41
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24387 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_use_dense#24387, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_f7fb47ae5bd74006847e0c37a0036a51_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= false
        for v46 = 1:v19
            for v47 = 1:v20
                let v48 = v2[v47,v46]
                    let v49 = v1[v47,v46]
                        v0[v47,v46] += v49
                        if !isequal(Finch.and(v48,isequal(v49,0.0)),false)
                            v18[v47,v46] <<Finch.initwrite(false)>>= Finch.and(v48,isequal(v49,0.0))
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v18,v10,v11,v12,v13,v14,v15,v16,v1,v0,v2,v17
    end
end)

function kernel_f7fb47ae5bd74006847e0c37a0036a51(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_f7fb47ae5bd74006847e0c37a0036a51_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 42
# arguments: ##unvisited_alt#24369_stored#24394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24369_stored#24395 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#24396 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#24387 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_use_dense#24387, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_657e76522c174399aae0c169a0fc03af

# block kernel 43
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#24373 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, #unvisited_nnz_count#24373
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_e2fe96b1647146aebc0d27d723e418a9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= false
        v18 .= 0
        for v46 = 1:v19
            for v47 = 1:v20
                let v48 = v2[v47,v46]
                    let v49 = v1[v47,v46]
                        v0[v47,v46] += v49
                        v17[v47,v46] <<Finch.initwrite(false)>>= Finch.and(v48,isequal(v49,0.0))
                        v18[] += !isequal(Finch.and(v48,isequal(v49,0.0)),false)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v2,v10,v11,v12,v13,v14,v15,v1,v0,v17,v16,v18
    end
end)

function kernel_e2fe96b1647146aebc0d27d723e418a9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_results = kernel_e2fe96b1647146aebc0d27d723e418a9_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12, v13, v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 44
# arguments: #unvisited_stored#24397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24387 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#24399 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_to_sparse#24399, #unvisited_use_dense#24387, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_473850ecd19c47d4aa6cbaa864e599ac

# block kernel 45
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24387 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_use_dense#24387, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_8592fe6244374d5b85002da553b41354

# block kernel 46
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24387 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_use_dense#24387, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_b446c14346474c85821eda47d7faafb7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v46 = 1:v19
            for v47 = 1:v20
                let v48 = v1[v47,v46]
                    v0[v47,v46] += v48
                    v2[v47,v46] &= isequal(v48,0.0)
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v2,v10,v11,v12,v13,v14,v15,v16,v1,v0,v17,v18
    end
end)

function kernel_b446c14346474c85821eda47d7faafb7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_b446c14346474c85821eda47d7faafb7_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 47
# arguments: #unvisited_use_dense#24387 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, #unvisited_use_dense#24387, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_d6c424ce3eca4e53a7d62129b04a251f

# block kernel 48
# arguments: #frontier_stored#24422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24423 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#24424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24426 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_est#24427 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24326_use_dense#24421 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_use_dense#24421, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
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
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Scalar{0.0, Float64}(0.0)
        v24 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_685ad00b50884213a3f7b51717d6f4db_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(v4[],v5[]),1)),(finch_size(v6,0) * finch_size(v6,1)))
        v24[] := (v23[] > (0.04 * (finch_size(v6,0) * finch_size(v6,1))))
        return v6,v24,v7,v8,v4,v9,v10,v11,v12,v13,v3,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

function kernel_685ad00b50884213a3f7b51717d6f4db(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v23 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v23))
    glam_s_v24 = Finch.Scalar{false, Bool}(glam_scalar_value(v24))
    glam_results = kernel_685ad00b50884213a3f7b51717d6f4db_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, v15, v16, v17, glam_s_v18, v19, v20, v21, v22, glam_s_v23, glam_s_v24)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v24, glam_s_v24)
    return map(x -> x === glam_s_v24 ? v24 : x === glam_s_v23 ? v23 : x === glam_s_v18 ? v18 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 49
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24326_alt#24401_nnz_count#24405 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ###frontier#24326_alt#24401_nnz_count#24405
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_8acd54a464454defb7f21cf2803ad6e2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v18 .= 0.0
        for v47 = 1:v20
            for v48 = 1:v21
                let v49 = v0[v48,v47]
                    if !isequal(v49,0.0)
                        for v50 = 1:v23
                            v18[v50,v47] += ((v49 * v1[v50,v48]) * v2[v50,v47])
                        end
                    end
                end
            end
        end
        v19 .= 0
        for v51 = 1:v20
            for v52 = 1:v23
                v19[] += !isequal(v18[v52,v51],0.0)
            end
        end
        return v18,v3,v4,v5,v6,v7,v8,v9,v10,v1,v11,v12,v13,v14,v15,v0,v16,v2,v17,v19
    end
end)

function kernel_8acd54a464454defb7f21cf2803ad6e2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_8acd54a464454defb7f21cf2803ad6e2_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v23)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 50
# arguments: ###frontier#24326_alt#24401_stored#24428 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24326_alt#24401_stored#24429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_use_dense#24421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24326_to_sparse#24430 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_to_sparse#24430, ##frontier#24326_use_dense#24421, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_9043c0e876754693b4a54b7b4a057cd5

# block kernel 51
# arguments: ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_use_dense#24421 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_use_dense#24421, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_b8f748a1d20c4d8cac078fe09410e08c

# block kernel 52
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_use_dense#24421 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_use_dense#24421, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_49a26332d44f49129caf7c1c3389768f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v19 .= 0.0
        for v47 = 1:v20
            for v48 = 1:v21
                let v49 = v0[v48,v47]
                    if !isequal(v49,0.0)
                        for v50 = 1:v23
                            let v51 = v2[v50,v47]
                                let v52 = v1[v50,v48]
                                    if !isequal(((v49 * v52) * v51),0.0)
                                        v19[v50,v47] += ((v49 * v52) * v51)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v19,v9,v10,v11,v1,v12,v13,v14,v15,v16,v0,v17,v2,v18
    end
end)

function kernel_49a26332d44f49129caf7c1c3389768f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_49a26332d44f49129caf7c1c3389768f_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20, v21, v23)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 53
# arguments: ##frontier#24326_use_dense#24421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_in_dense#24404, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_331261820b544fc786b3d17c5f24f93e

# block kernel 54
# arguments: #frontier_stored#24432 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#24433 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24369_stored#24435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_est#24436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24326_use_dense#24431 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_use_dense#24431, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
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
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ed3ef8cd07d8446f9f132256bbeea1cd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min(((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(v4[],v5[]),1)),(finch_size(v6,0) * finch_size(v6,1)))
        v23[] := (v22[] > (0.04 * (finch_size(v6,0) * finch_size(v6,1))))
        return v6,v23,v7,v8,v9,v4,v10,v11,v1,v12,v3,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_ed3ef8cd07d8446f9f132256bbeea1cd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_s_v22 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_results = kernel_ed3ef8cd07d8446f9f132256bbeea1cd_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v17 ? v17 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 55
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24326_alt#24401_nnz_count#24405 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24326_alt#24401, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ###frontier#24326_alt#24401_nnz_count#24405
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_450a57c997564d1dade79e71984603bb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v18 .= 0.0
        for v47 = 1:v20
            for v48 = 1:v21
                let v49 = v0[v48,v47]
                    if !isequal(v49,0.0)
                        for v50 = 1:v23
                            v18[v50,v47] += ((v49 * v1[v50,v48]) * v2[Finch.follow(v50),v47])
                        end
                    end
                end
            end
        end
        v19 .= 0
        for v51 = 1:v20
            for v52 = 1:v23
                v19[] += !isequal(v18[v52,v51],0.0)
            end
        end
        return v18,v3,v4,v5,v6,v7,v8,v2,v9,v1,v10,v11,v12,v13,v14,v0,v15,v16,v17,v19
    end
end)

function kernel_450a57c997564d1dade79e71984603bb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_450a57c997564d1dade79e71984603bb_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, v15, v16, v17, v18, glam_s_v19, v20, v21, v23)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 56
# arguments: ###frontier#24326_alt#24401_stored#24437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24326_alt#24401_stored#24438 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_use_dense#24431 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24326_to_sparse#24439 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_to_sparse#24439, ##frontier#24326_use_dense#24431, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_9043c0e876754693b4a54b7b4a057cd5

# block kernel 57
# arguments: ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_use_dense#24431 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_use_dense#24431, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_b8f748a1d20c4d8cac078fe09410e08c

# block kernel 58
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_use_dense#24431 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_use_dense#24431, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_f1dd03cd9a23499d8e93c815449883c4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v19 .= 0.0
        for v47 = 1:v20
            for v48 = 1:v21
                let v49 = v0[v48,v47]
                    if !isequal(v49,0.0)
                        for v50 = 1:v23
                            let v51 = v2[Finch.follow(v50),v47]
                                let v52 = v1[v50,v48]
                                    if !isequal(((v49 * v52) * v51),0.0)
                                        v19[v50,v47] += ((v49 * v52) * v51)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v19,v9,v2,v10,v1,v11,v12,v13,v14,v15,v0,v16,v17,v18
    end
end)

function kernel_f1dd03cd9a23499d8e93c815449883c4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_f1dd03cd9a23499d8e93c815449883c4_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, v16, v17, v18, v19, v20, v21, v23)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 59
# arguments: ##frontier#24326_use_dense#24431 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_in_dense#24404, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_331261820b544fc786b3d17c5f24f93e

# block kernel 60
# arguments: ##frontier#24326_stored#24363 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24326_stored#24364 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#24365 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#24362 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_in_dense#24404, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #frontier_use_dense#24362, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c44ec4672fa74643ba13fa822ee147a3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min((max(v0[],1) * max(v1[],1)),(finch_size(v2,0) * finch_size(v2,1)))
        v23[] := (v22[] > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v4,v5,v6,v7,v8,v9,v2,v23,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_c44ec4672fa74643ba13fa822ee147a3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_s_v22 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_results = kernel_c44ec4672fa74643ba13fa822ee147a3_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13, v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v17 ? v17 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 61
# arguments: ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#24357_nnz_count#24361 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_in_dense#24404, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ##frontier_alt#24357_nnz_count#24361
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_5c0d91549fe24f09bf899a0bd94b4a5f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= 0.0
        v20 .= 0
        for v48 = 1:v21
            for v49 = 1:v22
                let v50 = v0[v49,v48]
                    v19[v49,v48] <<Finch.initwrite(0.0)>>= v50
                    v20[] += !isequal(v50,0.0)
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v19,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20
    end
end)

function kernel_5c0d91549fe24f09bf899a0bd94b4a5f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_5c0d91549fe24f09bf899a0bd94b4a5f_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, v12, v13, glam_s_v14, v15, v16, v17, v18, v19, glam_s_v20, v21, v22)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v14 ? v14 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 62
# arguments: ##frontier_alt#24357_stored#24366 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24357_stored#24367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#24362 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#24368 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_in_dense#24404, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #frontier_to_sparse#24368, #frontier_use_dense#24362, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{false, Bool}(false)
        v23 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_837130980062436ab6441676b29e8643_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v3,v4,v5,v6,v7,v8,v9,v2,v23,v22,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_837130980062436ab6441676b29e8643(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_results = kernel_837130980062436ab6441676b29e8643_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13, v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v17 ? v17 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 63
# arguments: ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#24362 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_in_dense#24404, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #frontier_use_dense#24362, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_45e92ab65ca6417d92f12b1eb034d20d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        for v48 = 1:v21
            for v49 = 1:v22
                let v50 = v0[v49,v48]
                    if !isequal(v50,0.0)
                        v20[v49,v48] <<Finch.initwrite(0.0)>>= v50
                    end
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v20,v17,v18,v19
    end
end)

function kernel_45e92ab65ca6417d92f12b1eb034d20d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_45e92ab65ca6417d92f12b1eb034d20d_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20, v21, v22)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 64
# arguments: ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#24362 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_in_dense#24404, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #frontier_use_dense#24362, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_45e92ab65ca6417d92f12b1eb034d20d

# block kernel 65
# arguments: ##frontier#24326_stored#24363 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24326_stored#24364 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#24365 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#24362 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_in_dense#24404, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #frontier_use_dense#24362, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_c44ec4672fa74643ba13fa822ee147a3

# block kernel 66
# arguments: #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#24357_nnz_count#24361 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_in_dense#24404, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ##frontier_alt#24357_nnz_count#24361
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_bca2049bf25d4cdea8a180f151a62bff_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= 0.0
        v20 .= 0
        for v48 = 1:v21
            for v49 = 1:v22
                let v50 = v0[v49,v48]
                    v19[v49,v48] <<Finch.initwrite(0.0)>>= v50
                    v20[] += !isequal(v50,0.0)
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v19,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20
    end
end)

function kernel_bca2049bf25d4cdea8a180f151a62bff(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_bca2049bf25d4cdea8a180f151a62bff_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, v13, glam_s_v14, v15, v16, v17, v18, v19, glam_s_v20, v21, v22)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v14 ? v14 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 67
# arguments: ##frontier_alt#24357_stored#24366 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24357_stored#24367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#24362 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#24368 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_in_dense#24404, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #frontier_to_sparse#24368, #frontier_use_dense#24362, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
# reuses kernel_837130980062436ab6441676b29e8643

# block kernel 68
# arguments: #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#24362 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_in_dense#24404, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #frontier_use_dense#24362, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_f27246644ab74fc48594f2a04608620a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        for v48 = 1:v21
            for v49 = 1:v22
                let v50 = v0[v49,v48]
                    if !isequal(v50,0.0)
                        v20[v49,v48] <<Finch.initwrite(0.0)>>= v50
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v20,v17,v18,v19
    end
end)

function kernel_f27246644ab74fc48594f2a04608620a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_f27246644ab74fc48594f2a04608620a_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20, v21, v22)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 69
# arguments: #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#24362 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_in_dense#24404, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #frontier_use_dense#24362, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_4c870223da6b4be7b20c64116b830323_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        for v48 = 1:v21
            for v49 = 1:v22
                let v50 = v0[v49,v48]
                    if !isequal(v50,0.0)
                        v20[v49,v48] <<Finch.initwrite(0.0)>>= v50
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v20,v17,v18,v19
    end
end)

function kernel_4c870223da6b4be7b20c64116b830323(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_4c870223da6b4be7b20c64116b830323_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20, v21, v22)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 70
# arguments: #frontier_use_dense#24362 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24360 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_in_dense#24404, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #frontier_in_dense#24360, #frontier_use_dense#24362, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_1017ff8d8e8f4e3399564f7b6da77d52_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v21,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

function kernel_1017ff8d8e8f4e3399564f7b6da77d52(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_1017ff8d8e8f4e3399564f7b6da77d52_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v16 ? v16 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 71
# arguments: #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24360 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_in_dense#24404, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #frontier_in_dense#24360, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Scalar{false, Bool}(false)
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_8c7e7119bdab4f5d948f3a211416b063_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v49 = 1:v22
            for v50 = 1:v23
                v21[] |= (v0[v50,v49] > 0.0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21,v18,v19,v20
    end
end)

function kernel_8c7e7119bdab4f5d948f3a211416b063(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_8c7e7119bdab4f5d948f3a211416b063_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, v22, v23)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v16 ? v16 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 72
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_alt#24401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24357 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24360 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24369 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_alt#24401, ##frontier#24326_in_dense#24404, #G_stored#24408, #G_stored#24415, #G_stored#24425, #G_stored#24434, #frontier#24326, #frontier_alt#24357, #frontier_in_dense#24360, #unvisited_alt#24369, #unvisited_in_dense#24372, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Scalar{false, Bool}(false)
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_751c3d00ccdb44c5a903f7882e715e7f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v49 = 1:v22
            for v50 = 1:v23
                v21[] |= (v0[v50,v49] > 0.0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v0,v21,v18,v19,v20
    end
end)

function kernel_751c3d00ccdb44c5a903f7882e715e7f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_751c3d00ccdb44c5a903f7882e715e7f_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, glam_s_v11, v12, v13, v14, v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, v23)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v17 ? v17 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 73
# arguments: #unvisited_in_dense#24372 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24326_in_dense#24404 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#24400 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24326_in_dense#24404, #unvisited_in_alt#24400, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 74
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#24349 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#24441 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#24442 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #condition#24349, #init_arg#24441, #init_arg#24442, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 75
# arguments: upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#24349 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#24453 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#24454 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#24440, #W_in_dense#24443, #condition#24349, #init_arg#24453, #init_arg#24454, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 76
# arguments: #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#24349 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#24455 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24440, #W_in_dense#24443, #condition#24349, #upd_alt#24452, #upd_in_dense#24455, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 77
# arguments: H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24350 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#24351 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#24440, #init_arg#24350, #init_arg#24351, #upd_alt#24452, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 78
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#24324 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24352 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_slice#24324, #W_alt#24440, #upd_alt#24452, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 79
# arguments: ##H_slice#24324_stored#24446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#24324_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_slice#24324 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#24445 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#24324, #W_alt#24440, #W_use_dense#24445, #upd_alt#24452, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 80
# arguments: #H_slice#24324 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#24440_nnz_count#24444 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#24440, #upd_alt#24452, G, H, S, W, bc_update, d, paths, upd, ##W_alt#24440_nnz_count#24444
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

# block kernel 81
# arguments: ##W_alt#24440_stored#24449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#24440_stored#24450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#24445 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#24451 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24440, #W_to_sparse#24451, #W_use_dense#24445, #upd_alt#24452, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 82
# arguments: #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#24445 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#24440, #W_use_dense#24445, #upd_alt#24452, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 83
# arguments: #H_slice#24324 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#24445 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#24440, #W_use_dense#24445, #upd_alt#24452, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 84
# arguments: #W_use_dense#24445 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#24353 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#24354 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#24440, #W_in_dense#24443, #W_use_dense#24445, #init_arg#24353, #init_arg#24354, #upd_alt#24452, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 85
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#24325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#24445 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24355 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_slice#24325, #W_alt#24440, #W_in_dense#24443, #W_use_dense#24445, #upd_alt#24452, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 86
# arguments: ##H_slice#24325_stored#24458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#24325_stored#24459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_slice#24325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#24460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#24457 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#24325, #W_alt#24440, #W_in_dense#24443, #upd_alt#24452, #upd_use_dense#24457, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 87
# arguments: #H_slice#24325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#24452_nnz_count#24456 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#24440, #W_in_dense#24443, #upd_alt#24452, G, H, S, W, bc_update, d, paths, upd, ##upd_alt#24452_nnz_count#24456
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

# block kernel 88
# arguments: ##upd_alt#24452_stored#24461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#24452_stored#24462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#24457 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#24463 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24440, #W_in_dense#24443, #upd_alt#24452, #upd_to_sparse#24463, #upd_use_dense#24457, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 89
# arguments: #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#24457 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#24440, #W_in_dense#24443, #upd_alt#24452, #upd_use_dense#24457, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 90
# arguments: #H_slice#24325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#24457 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#24440, #W_in_dense#24443, #upd_alt#24452, #upd_use_dense#24457, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 91
# arguments: #upd_use_dense#24457 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#24455 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24440, #W_in_dense#24443, #upd_alt#24452, #upd_in_dense#24455, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 92
# arguments: ##H_slice#24325_stored#24465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#24325_stored#24466 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_slice#24325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#24467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#24464 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#24325, #W_alt#24440, #W_in_dense#24443, #upd_alt#24452, #upd_use_dense#24464, G, H, S, W, bc_update, d, paths, upd
# reuses kernel_2513f6d4819444aeabec5e797f43720e

# block kernel 93
# arguments: #H_slice#24325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#24452_nnz_count#24456 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#24440, #W_in_dense#24443, #upd_alt#24452, G, H, S, W, bc_update, d, paths, upd, ##upd_alt#24452_nnz_count#24456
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

# block kernel 94
# arguments: ##upd_alt#24452_stored#24468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#24452_stored#24469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#24464 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#24470 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24440, #W_in_dense#24443, #upd_alt#24452, #upd_to_sparse#24470, #upd_use_dense#24464, G, H, S, W, bc_update, d, paths, upd
# reuses kernel_492cd52f4da948b4a8bdc96640dfb60d

# block kernel 95
# arguments: #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#24464 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#24440, #W_in_dense#24443, #upd_alt#24452, #upd_use_dense#24464, G, H, S, W, bc_update, d, paths, upd
# reuses kernel_f974fe7ef3534c828d95fbfced936d2c

# block kernel 96
# arguments: #H_slice#24325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#24464 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#24440, #W_in_dense#24443, #upd_alt#24452, #upd_use_dense#24464, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 97
# arguments: #upd_use_dense#24464 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#24455 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24440, #W_in_dense#24443, #upd_alt#24452, #upd_in_dense#24455, G, H, S, W, bc_update, d, paths, upd
# reuses kernel_d4752e64ef4640fd83077bf6770014e2

# block kernel 98
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#24455 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#24440, #W_in_dense#24443, #upd_alt#24452, #upd_in_dense#24455, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 99
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#24455 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#24440, #W_in_dense#24443, #upd_alt#24452, #upd_in_dense#24455, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 100
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#24440 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24443 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#24455 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#24328 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#24349 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24440, #W_in_dense#24443, #condition#24349, #upd_alt#24452, #upd_in_dense#24455, G, H, S, W, bc_update, d, paths, upd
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

# block kernel 101
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ns :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#24327 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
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
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))
glam_alloc_6(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1, 1)))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1)))

function betweenness(G, S)
    local _init_arg_24331, _init_arg_24332, paths, _init_arg_24333, _init_arg_24334, _init_arg_24335, H, _init_arg_24336, _init_arg_24337, unvisited, _unvisited_nnz_count_24373, _init_arg_24338, _init_arg_24339, bc_update, _init_arg_24340, _init_arg_24341, W, _init_arg_24342, _init_arg_24343, upd, frontier, d, nonempty, _init_arg_24345, _init_arg_24346, _frontier_24326, _init_arg_24358, _init_arg_24359, _frontier_alt_24357, __frontier_alt_24357_nnz_count_24361, _frontier_in_dense_24360, _init_arg_24370, _init_arg_24371, _unvisited_alt_24369, _unvisited_in_dense_24372, _init_arg_24402, _init_arg_24403, __frontier_24326_alt_24401, ___frontier_24326_alt_24401_nnz_count_24405, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _init_arg_24348, _unvisited_stored_24375, _unvisited_stored_24376, _unvisited_est_24377, _unvisited_use_dense_24374, _unvisited_nnz_delta_25231, _unvisited_stored_24378, _unvisited_stored_24379, _unvisited_to_sparse_24380, __unvisited_alt_24369_stored_24381, __unvisited_alt_24369_stored_24382, _unvisited_est_24383, _unvisited_stored_24384, _unvisited_stored_24385, _unvisited_to_sparse_24386, _unvisited_stored_24407, _unvisited_stored_24409, __frontier_24326_est_24410, __frontier_24326_use_dense_24406, ___frontier_24326_alt_24401_stored_24411, ___frontier_24326_alt_24401_stored_24412, __frontier_24326_to_sparse_24413, __unvisited_alt_24369_stored_24416, __frontier_24326_est_24417, __frontier_24326_use_dense_24414, ___frontier_24326_alt_24401_stored_24418, ___frontier_24326_alt_24401_stored_24419, __frontier_24326_to_sparse_24420, _unvisited_stored_24388, _unvisited_stored_24389, _unvisited_est_24390, _unvisited_use_dense_24387, _unvisited_nnz_delta_26847, _unvisited_stored_24391, _unvisited_stored_24392, _unvisited_to_sparse_24393, __unvisited_alt_24369_stored_24394, __unvisited_alt_24369_stored_24395, _unvisited_est_24396, _unvisited_stored_24397, _unvisited_stored_24398, _unvisited_to_sparse_24399, _frontier_stored_24422, _unvisited_stored_24423, _frontier_stored_24424, _unvisited_stored_24426, __frontier_24326_est_24427, __frontier_24326_use_dense_24421, ___frontier_24326_alt_24401_stored_24428, ___frontier_24326_alt_24401_stored_24429, __frontier_24326_to_sparse_24430, _frontier_stored_24432, _frontier_stored_24433, __unvisited_alt_24369_stored_24435, __frontier_24326_est_24436, __frontier_24326_use_dense_24431, ___frontier_24326_alt_24401_stored_24437, ___frontier_24326_alt_24401_stored_24438, __frontier_24326_to_sparse_24439, __frontier_24326_stored_24363, __frontier_24326_stored_24364, _frontier_est_24365, _frontier_use_dense_24362, __frontier_alt_24357_stored_24366, __frontier_alt_24357_stored_24367, _frontier_to_sparse_24368, _unvisited_in_alt_24400, _condition_24349, _init_arg_24441, _init_arg_24442, _W_alt_24440, __W_alt_24440_nnz_count_24444, _W_in_dense_24443, _init_arg_24453, _init_arg_24454, _upd_alt_24452, __upd_alt_24452_nnz_count_24456, _upd_in_dense_24455, _init_arg_24350, _init_arg_24351, _H_slice_24324, _init_arg_24352, __H_slice_24324_stored_24446, __H_slice_24324_stored_24447, _W_est_24448, _W_use_dense_24445, __W_alt_24440_stored_24449, __W_alt_24440_stored_24450, _W_to_sparse_24451, _init_arg_24353, _init_arg_24354, _H_slice_24325, _init_arg_24355, __H_slice_24325_stored_24458, __H_slice_24325_stored_24459, _upd_est_24460, _upd_use_dense_24457, __upd_alt_24452_stored_24461, __upd_alt_24452_stored_24462, _upd_to_sparse_24463, __H_slice_24325_stored_24465, __H_slice_24325_stored_24466, _upd_est_24467, _upd_use_dense_24464, __upd_alt_24452_stored_24468, __upd_alt_24452_stored_24469, _upd_to_sparse_24470, _d_24328, ns, centrality, _centrality_24327
    glam_args = (G, S, )
    _init_arg_24331 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_24332 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_24331, _init_arg_24332, G, S, ) = kernel_9f4080b5983a4740b33589766add8b80(S, G, _init_arg_24331, _init_arg_24332)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24331[]) * Int(_init_arg_24332[]))), Int(_init_arg_24332[])), Int(_init_arg_24331[])))
    _init_arg_24331 = glam_release!(_init_arg_24331, glam_args)
    _init_arg_24332 = glam_release!(_init_arg_24332, glam_args)
    _init_arg_24333 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_24334 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_24335 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_24333, _init_arg_24334, _init_arg_24335, G, S, paths, ) = kernel_69aa4fbb6c4843ffb8028a21c07b8a05(G, S, paths, _init_arg_24333, _init_arg_24334, _init_arg_24335)
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_init_arg_24335[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(_init_arg_24334[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_init_arg_24334[])), Int(_init_arg_24333[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    _init_arg_24333 = glam_release!(_init_arg_24333, glam_args)
    _init_arg_24334 = glam_release!(_init_arg_24334, glam_args)
    _init_arg_24335 = glam_release!(_init_arg_24335, glam_args)
    _init_arg_24336 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_24337 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_24336, _init_arg_24337, G, H, S, paths, ) = kernel_849104a2e49e4f8f80880de7234b08e9(S, G, H, paths, _init_arg_24336, _init_arg_24337)
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_24336[]) * Int(_init_arg_24337[]))), Int(_init_arg_24337[])), Int(_init_arg_24336[])))
    _init_arg_24336 = glam_release!(_init_arg_24336, glam_args)
    _init_arg_24337 = glam_release!(_init_arg_24337, glam_args)
    _unvisited_nnz_count_24373 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_24373 = glam_release!(_unvisited_nnz_count_24373, glam_args)
    _init_arg_24338 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_24339 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_24338, _init_arg_24339, G, H, S, paths, unvisited, ) = kernel_94a1f6e1e4e74ac78c6d7dc42c178507(S, G, H, paths, unvisited, _init_arg_24338, _init_arg_24339)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24338[]) * Int(_init_arg_24339[]))), Int(_init_arg_24339[])), Int(_init_arg_24338[])))
    _init_arg_24338 = glam_release!(_init_arg_24338, glam_args)
    _init_arg_24339 = glam_release!(_init_arg_24339, glam_args)
    _init_arg_24340 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_24341 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_24340, _init_arg_24341, G, H, S, bc_update, paths, unvisited, ) = kernel_709168a86ef441dc9692fad7ab449e59(S, G, H, bc_update, paths, unvisited, _init_arg_24340, _init_arg_24341)
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24340[]) * Int(_init_arg_24341[]))), Int(_init_arg_24341[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_24340[]) + 1)), zeros(Bool, Int(_init_arg_24340[]) * Int(_init_arg_24341[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_24340[])))
    _init_arg_24340 = glam_release!(_init_arg_24340, glam_args)
    _init_arg_24341 = glam_release!(_init_arg_24341, glam_args)
    _init_arg_24342 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_24343 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_24342, _init_arg_24343, G, H, S, W, bc_update, paths, unvisited, ) = kernel_c1766819b974444ab2619501f70c324d(S, G, H, W, bc_update, paths, unvisited, _init_arg_24342, _init_arg_24343)
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24342[]) * Int(_init_arg_24343[]))), Int(_init_arg_24343[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_24342[]) + 1)), zeros(Bool, Int(_init_arg_24342[]) * Int(_init_arg_24343[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_24342[])))
    _init_arg_24342 = glam_release!(_init_arg_24342, glam_args)
    _init_arg_24343 = glam_release!(_init_arg_24343, glam_args)
    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_24345 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_24346 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _unvisited_nnz_count_24373 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_24345, _init_arg_24346, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, _unvisited_nnz_count_24373, ) = kernel_d6ddb56481d04925ad05c50b0e4eea60(S, paths, unvisited, G, H, W, bc_update, upd, frontier, d, nonempty, _init_arg_24345, _init_arg_24346, _unvisited_nnz_count_24373, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    _frontier_24326 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24345[]) * Int(_init_arg_24346[]))), Int(_init_arg_24346[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_24345[]) + 1)), zeros(Bool, Int(_init_arg_24345[]) * Int(_init_arg_24346[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_24345[])))
    _init_arg_24345 = glam_release!(_init_arg_24345, glam_args)
    _init_arg_24346 = glam_release!(_init_arg_24346, glam_args)
    _init_arg_24358 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_24359 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_24326, _init_arg_24358, _init_arg_24359, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, ) = kernel_d0b4fb756ef34e80a7465de8d84a3e91(frontier, _frontier_24326, G, H, S, W, bc_update, d, nonempty, paths, unvisited, upd, _init_arg_24358, _init_arg_24359)
    _frontier_alt_24357 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24358[]) * Int(_init_arg_24359[]))), Int(_init_arg_24359[])), Int(_init_arg_24358[])))
    _init_arg_24358 = glam_release!(_init_arg_24358, glam_args)
    _init_arg_24359 = glam_release!(_init_arg_24359, glam_args)
    __frontier_alt_24357_nnz_count_24361 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_alt_24357_nnz_count_24361 = glam_release!(__frontier_alt_24357_nnz_count_24361, glam_args)
    _frontier_in_dense_24360 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_24370 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_24371 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_24326, _frontier_alt_24357, _frontier_in_dense_24360, _init_arg_24370, _init_arg_24371, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, ) = kernel_6e8e9c39037548579678f10fe678e6e0(unvisited, _frontier_24326, _frontier_alt_24357, G, H, S, W, bc_update, d, frontier, nonempty, paths, upd, _frontier_in_dense_24360, _init_arg_24370, _init_arg_24371)
    _unvisited_alt_24369 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_24370[]) * Int(_init_arg_24371[]))), Int(_init_arg_24371[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_24370[]) + 1)), zeros(Bool, Int(_init_arg_24370[]) * Int(_init_arg_24371[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_24370[])))
    _init_arg_24370 = glam_release!(_init_arg_24370, glam_args)
    _init_arg_24371 = glam_release!(_init_arg_24371, glam_args)
    _unvisited_in_dense_24372 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_24402 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_24403 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_24326, _frontier_alt_24357, _frontier_in_dense_24360, _init_arg_24402, _init_arg_24403, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, ) = kernel_bcc657de2d974db68087d46a29bd63ff(_frontier_24326, _frontier_alt_24357, _frontier_in_dense_24360, _unvisited_alt_24369, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, _unvisited_in_dense_24372, _init_arg_24402, _init_arg_24403)
    __frontier_24326_alt_24401 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24402[]) * Int(_init_arg_24403[]))), Int(_init_arg_24403[])), Int(_init_arg_24402[])))
    _init_arg_24402 = glam_release!(_init_arg_24402, glam_args)
    _init_arg_24403 = glam_release!(_init_arg_24403, glam_args)
    ___frontier_24326_alt_24401_nnz_count_24405 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_24326_in_dense_24404 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _frontier_24326, _frontier_alt_24357, _frontier_in_dense_24360, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, ) = kernel_8832bdbd777342d6be59754fbec4b072(__frontier_24326_alt_24401, _frontier_24326, _frontier_alt_24357, _frontier_in_dense_24360, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, __frontier_24326_in_dense_24404)
    _G_stored_24408 = glam_dimension_size(G, 1)
    _G_stored_24415 = glam_dimension_size(G, 1)
    _G_stored_24425 = glam_dimension_size(G, 1)
    _G_stored_24434 = glam_dimension_size(G, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _frontier_in_dense_24360, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_46cb96d6538d4f2d966ab9a1492349e3(d, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _frontier_in_dense_24360, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, frontier, paths, unvisited, upd)
        __frontier_24326_in_dense_24404 = glam_release!(__frontier_24326_in_dense_24404, glam_args)
        if _frontier_in_dense_24360[]
            _frontier_in_dense_24360 = glam_release!(_frontier_in_dense_24360, glam_args)
            _init_arg_24348 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_b2e0e7c9bf6f435ba8edda81512e4584(d, H, _frontier_alt_24357, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _unvisited_alt_24369, _unvisited_in_dense_24372, G, S, W, bc_update, frontier, paths, unvisited, upd, _init_arg_24348, finch_size(_frontier_alt_24357, 0), finch_size(_frontier_alt_24357, 1))
            _init_arg_24348 = glam_release!(_init_arg_24348, glam_args)
            if _unvisited_in_dense_24372[]
                _unvisited_in_dense_24372 = glam_release!(_unvisited_in_dense_24372, glam_args)
                _unvisited_stored_24375 = glam_nnz(unvisited, _unvisited_nnz_count_24373, 0)
                _unvisited_stored_24376 = glam_nnz(unvisited, _unvisited_nnz_count_24373, 1)
                _unvisited_est_24377 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_24374 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_use_dense_24374, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_657e76522c174399aae0c169a0fc03af(_unvisited_stored_24375, _unvisited_stored_24376, unvisited, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_est_24377, _unvisited_use_dense_24374)
                _unvisited_est_24377 = glam_release!(_unvisited_est_24377, glam_args)
                _unvisited_stored_24375 = glam_release!(_unvisited_stored_24375, glam_args)
                _unvisited_stored_24376 = glam_release!(_unvisited_stored_24376, glam_args)
                if _unvisited_use_dense_24374[]
                    _unvisited_nnz_delta_25231 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _unvisited_nnz_count_24373, ) = kernel_ca23540a65984284bf8bc33a1d18468b(paths, _frontier_alt_24357, unvisited, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _unvisited_alt_24369, G, H, S, W, bc_update, d, frontier, upd, _unvisited_nnz_count_24373, _unvisited_nnz_delta_25231, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_nnz_delta_25231 = glam_release!(_unvisited_nnz_delta_25231, glam_args)
                    _unvisited_use_dense_24374 = glam_release!(_unvisited_use_dense_24374, glam_args)
                    _unvisited_stored_24378 = glam_nnz(unvisited, _unvisited_nnz_count_24373, 0)
                    _unvisited_stored_24379 = glam_nnz(unvisited, _unvisited_nnz_count_24373, 1)
                    _unvisited_use_dense_24374 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_24380 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_to_sparse_24380, _unvisited_use_dense_24374, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_473850ecd19c47d4aa6cbaa864e599ac(_unvisited_stored_24378, _unvisited_stored_24379, unvisited, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_use_dense_24374, _unvisited_to_sparse_24380)
                    _unvisited_stored_24378 = glam_release!(_unvisited_stored_24378, glam_args)
                    _unvisited_stored_24379 = glam_release!(_unvisited_stored_24379, glam_args)
                    if _unvisited_to_sparse_24380[]
                        _unvisited_to_sparse_24380 = glam_release!(_unvisited_to_sparse_24380, glam_args)
                        _unvisited_alt_24369 = glam_release!(_unvisited_alt_24369, glam_args)
                        _unvisited_alt_24369 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_use_dense_24374, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_8592fe6244374d5b85002da553b41354(unvisited, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_use_dense_24374, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_alt_24369, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_24380 = glam_release!(_unvisited_to_sparse_24380, glam_args)
                    end
                else
                    _unvisited_alt_24369 = glam_release!(_unvisited_alt_24369, glam_args)
                    _unvisited_alt_24369 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(paths, 0), finch_size(paths, 1), ))
                    (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_use_dense_24374, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_5913e8349c32420aaa58b72ebe63aff4(paths, _frontier_alt_24357, unvisited, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _unvisited_use_dense_24374, G, H, S, W, bc_update, d, frontier, upd, _unvisited_alt_24369, finch_size(paths, 0), finch_size(paths, 1))
                end
            else
                _unvisited_in_dense_24372 = glam_release!(_unvisited_in_dense_24372, glam_args)
                __unvisited_alt_24369_stored_24381 = glam_dimension_size(_unvisited_alt_24369, 0)
                __unvisited_alt_24369_stored_24382 = glam_dimension_size(_unvisited_alt_24369, 1)
                _unvisited_est_24383 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_24374 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_use_dense_24374, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_657e76522c174399aae0c169a0fc03af(__unvisited_alt_24369_stored_24381, __unvisited_alt_24369_stored_24382, unvisited, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_est_24383, _unvisited_use_dense_24374)
                __unvisited_alt_24369_stored_24381 = glam_release!(__unvisited_alt_24369_stored_24381, glam_args)
                __unvisited_alt_24369_stored_24382 = glam_release!(__unvisited_alt_24369_stored_24382, glam_args)
                _unvisited_est_24383 = glam_release!(_unvisited_est_24383, glam_args)
                if _unvisited_use_dense_24374[]
                    _unvisited_nnz_count_24373 = glam_release!(_unvisited_nnz_count_24373, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(paths, 0), finch_size(paths, 1), ))
                    _unvisited_nnz_count_24373 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _unvisited_nnz_count_24373, ) = kernel_86eb3ae766014ce9aac66e19f7bb6183(paths, _frontier_alt_24357, _unvisited_alt_24369, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, G, H, S, W, bc_update, d, frontier, upd, unvisited, _unvisited_nnz_count_24373, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_use_dense_24374 = glam_release!(_unvisited_use_dense_24374, glam_args)
                    _unvisited_stored_24384 = glam_nnz(unvisited, _unvisited_nnz_count_24373, 0)
                    _unvisited_stored_24385 = glam_nnz(unvisited, _unvisited_nnz_count_24373, 1)
                    _unvisited_use_dense_24374 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_24386 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_to_sparse_24386, _unvisited_use_dense_24374, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_473850ecd19c47d4aa6cbaa864e599ac(_unvisited_stored_24384, _unvisited_stored_24385, unvisited, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_use_dense_24374, _unvisited_to_sparse_24386)
                    _unvisited_stored_24384 = glam_release!(_unvisited_stored_24384, glam_args)
                    _unvisited_stored_24385 = glam_release!(_unvisited_stored_24385, glam_args)
                    if _unvisited_to_sparse_24386[]
                        _unvisited_to_sparse_24386 = glam_release!(_unvisited_to_sparse_24386, glam_args)
                        _unvisited_alt_24369 = glam_release!(_unvisited_alt_24369, glam_args)
                        _unvisited_alt_24369 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_use_dense_24374, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_8592fe6244374d5b85002da553b41354(unvisited, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_use_dense_24374, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_alt_24369, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_24386 = glam_release!(_unvisited_to_sparse_24386, glam_args)
                    end
                else
                    (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_use_dense_24374, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_d9eeff0a24174491b9b47b1048e2cac5(paths, _frontier_alt_24357, _unvisited_alt_24369, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _unvisited_use_dense_24374, G, H, S, W, bc_update, d, frontier, unvisited, upd, finch_size(paths, 0), finch_size(paths, 1))
                end
            end
            _unvisited_in_dense_24372 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, _unvisited_use_dense_24374, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_d6c424ce3eca4e53a7d62129b04a251f(_unvisited_use_dense_24374, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _unvisited_in_dense_24372)
            if _unvisited_use_dense_24374[]
                _unvisited_use_dense_24374 = glam_release!(_unvisited_use_dense_24374, glam_args)
                _unvisited_stored_24407 = glam_nnz(unvisited, _unvisited_nnz_count_24373, 0)
                _unvisited_stored_24409 = glam_nnz(unvisited, _unvisited_nnz_count_24373, 1)
                __frontier_24326_est_24410 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_24326_use_dense_24406 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24326_alt_24401, __frontier_24326_use_dense_24406, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_78ff0f12e9114433931bb07761777d62(_frontier_alt_24357, _unvisited_stored_24407, G, _G_stored_24408, _unvisited_stored_24409, __frontier_24326_alt_24401, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _unvisited_alt_24369, _unvisited_in_dense_24372, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_24326_est_24410, __frontier_24326_use_dense_24406)
                __frontier_24326_est_24410 = glam_release!(__frontier_24326_est_24410, glam_args)
                _unvisited_stored_24407 = glam_release!(_unvisited_stored_24407, glam_args)
                _unvisited_stored_24409 = glam_release!(_unvisited_stored_24409, glam_args)
                if __frontier_24326_use_dense_24406[]
                    ___frontier_24326_alt_24401_nnz_count_24405 = glam_release!(___frontier_24326_alt_24401_nnz_count_24405, glam_args)
                    __frontier_24326_alt_24401 = glam_release!(__frontier_24326_alt_24401, glam_args)
                    __frontier_24326_alt_24401 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_24357, 0), finch_size(G, 1), ))
                    ___frontier_24326_alt_24401_nnz_count_24405 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ___frontier_24326_alt_24401_nnz_count_24405, ) = kernel_e9399dbb6ff14803b61cb8d12ce0bafb(_frontier_alt_24357, G, unvisited, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _unvisited_alt_24369, _unvisited_in_dense_24372, H, S, W, bc_update, d, frontier, paths, upd, __frontier_24326_alt_24401, ___frontier_24326_alt_24401_nnz_count_24405, finch_size(_frontier_alt_24357, 0), finch_size(_frontier_alt_24357, 1), finch_size(G, 1))
                    __frontier_24326_use_dense_24406 = glam_release!(__frontier_24326_use_dense_24406, glam_args)
                    ___frontier_24326_alt_24401_stored_24411 = glam_nnz(__frontier_24326_alt_24401, ___frontier_24326_alt_24401_nnz_count_24405, 0)
                    ___frontier_24326_alt_24401_stored_24412 = glam_nnz(__frontier_24326_alt_24401, ___frontier_24326_alt_24401_nnz_count_24405, 1)
                    __frontier_24326_use_dense_24406 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_24326_to_sparse_24413 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_24326_alt_24401, __frontier_24326_to_sparse_24413, __frontier_24326_use_dense_24406, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_9043c0e876754693b4a54b7b4a057cd5(___frontier_24326_alt_24401_stored_24411, ___frontier_24326_alt_24401_stored_24412, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_24326_use_dense_24406, __frontier_24326_to_sparse_24413)
                    ___frontier_24326_alt_24401_stored_24411 = glam_release!(___frontier_24326_alt_24401_stored_24411, glam_args)
                    ___frontier_24326_alt_24401_stored_24412 = glam_release!(___frontier_24326_alt_24401_stored_24412, glam_args)
                    if __frontier_24326_to_sparse_24413[]
                        __frontier_24326_to_sparse_24413 = glam_release!(__frontier_24326_to_sparse_24413, glam_args)
                        _frontier_24326 = glam_release!(_frontier_24326, glam_args)
                        _frontier_24326 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_24326_alt_24401, 0), finch_size(__frontier_24326_alt_24401, 1), ))
                        (__frontier_24326_alt_24401, __frontier_24326_use_dense_24406, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_b8f748a1d20c4d8cac078fe09410e08c(__frontier_24326_alt_24401, __frontier_24326_use_dense_24406, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_24326, finch_size(__frontier_24326_alt_24401, 0), finch_size(__frontier_24326_alt_24401, 1))
                    else
                        __frontier_24326_to_sparse_24413 = glam_release!(__frontier_24326_to_sparse_24413, glam_args)
                    end
                else
                    _frontier_24326 = glam_release!(_frontier_24326, glam_args)
                    _frontier_24326 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_24357, 0), finch_size(G, 1), ))
                    (__frontier_24326_alt_24401, __frontier_24326_use_dense_24406, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_2bdc944ccf9542a5969e64d0209eb139(_frontier_alt_24357, G, unvisited, __frontier_24326_alt_24401, __frontier_24326_use_dense_24406, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _unvisited_alt_24369, _unvisited_in_dense_24372, H, S, W, bc_update, d, frontier, paths, upd, _frontier_24326, finch_size(_frontier_alt_24357, 0), finch_size(_frontier_alt_24357, 1), finch_size(G, 1))
                end
                __frontier_24326_in_dense_24404 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_331261820b544fc786b3d17c5f24f93e(__frontier_24326_use_dense_24406, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_24326_in_dense_24404)
                __frontier_24326_use_dense_24406 = glam_release!(__frontier_24326_use_dense_24406, glam_args)
            else
                _unvisited_use_dense_24374 = glam_release!(_unvisited_use_dense_24374, glam_args)
                __unvisited_alt_24369_stored_24416 = glam_dimension_size(_unvisited_alt_24369, 1)
                __frontier_24326_est_24417 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_24326_use_dense_24414 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24326_alt_24401, __frontier_24326_use_dense_24414, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_5f297ad957f0426180dcf6ed9a08afe6(_frontier_alt_24357, _unvisited_alt_24369, G, _G_stored_24415, __unvisited_alt_24369_stored_24416, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24425, _G_stored_24434, _frontier_24326, _unvisited_in_dense_24372, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_24326_est_24417, __frontier_24326_use_dense_24414)
                __frontier_24326_est_24417 = glam_release!(__frontier_24326_est_24417, glam_args)
                __unvisited_alt_24369_stored_24416 = glam_release!(__unvisited_alt_24369_stored_24416, glam_args)
                if __frontier_24326_use_dense_24414[]
                    ___frontier_24326_alt_24401_nnz_count_24405 = glam_release!(___frontier_24326_alt_24401_nnz_count_24405, glam_args)
                    __frontier_24326_alt_24401 = glam_release!(__frontier_24326_alt_24401, glam_args)
                    __frontier_24326_alt_24401 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_24357, 0), finch_size(G, 1), ))
                    ___frontier_24326_alt_24401_nnz_count_24405 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ___frontier_24326_alt_24401_nnz_count_24405, ) = kernel_640dbc94710d4259a1a82a9168f32e12(_frontier_alt_24357, G, _unvisited_alt_24369, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _unvisited_in_dense_24372, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_24326_alt_24401, ___frontier_24326_alt_24401_nnz_count_24405, finch_size(_frontier_alt_24357, 0), finch_size(_frontier_alt_24357, 1), finch_size(G, 1))
                    __frontier_24326_use_dense_24414 = glam_release!(__frontier_24326_use_dense_24414, glam_args)
                    ___frontier_24326_alt_24401_stored_24418 = glam_nnz(__frontier_24326_alt_24401, ___frontier_24326_alt_24401_nnz_count_24405, 0)
                    ___frontier_24326_alt_24401_stored_24419 = glam_nnz(__frontier_24326_alt_24401, ___frontier_24326_alt_24401_nnz_count_24405, 1)
                    __frontier_24326_use_dense_24414 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_24326_to_sparse_24420 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_24326_alt_24401, __frontier_24326_to_sparse_24420, __frontier_24326_use_dense_24414, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_9043c0e876754693b4a54b7b4a057cd5(___frontier_24326_alt_24401_stored_24418, ___frontier_24326_alt_24401_stored_24419, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_24326_use_dense_24414, __frontier_24326_to_sparse_24420)
                    ___frontier_24326_alt_24401_stored_24418 = glam_release!(___frontier_24326_alt_24401_stored_24418, glam_args)
                    ___frontier_24326_alt_24401_stored_24419 = glam_release!(___frontier_24326_alt_24401_stored_24419, glam_args)
                    if __frontier_24326_to_sparse_24420[]
                        __frontier_24326_to_sparse_24420 = glam_release!(__frontier_24326_to_sparse_24420, glam_args)
                        _frontier_24326 = glam_release!(_frontier_24326, glam_args)
                        _frontier_24326 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_24326_alt_24401, 0), finch_size(__frontier_24326_alt_24401, 1), ))
                        (__frontier_24326_alt_24401, __frontier_24326_use_dense_24414, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_b8f748a1d20c4d8cac078fe09410e08c(__frontier_24326_alt_24401, __frontier_24326_use_dense_24414, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_24326, finch_size(__frontier_24326_alt_24401, 0), finch_size(__frontier_24326_alt_24401, 1))
                    else
                        __frontier_24326_to_sparse_24420 = glam_release!(__frontier_24326_to_sparse_24420, glam_args)
                    end
                else
                    _frontier_24326 = glam_release!(_frontier_24326, glam_args)
                    _frontier_24326 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_24357, 0), finch_size(G, 1), ))
                    (__frontier_24326_alt_24401, __frontier_24326_use_dense_24414, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_198a0ed254834162999040212ddf9bbf(_frontier_alt_24357, G, _unvisited_alt_24369, __frontier_24326_alt_24401, __frontier_24326_use_dense_24414, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _unvisited_in_dense_24372, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_24326, finch_size(_frontier_alt_24357, 0), finch_size(_frontier_alt_24357, 1), finch_size(G, 1))
                end
                __frontier_24326_in_dense_24404 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_331261820b544fc786b3d17c5f24f93e(__frontier_24326_use_dense_24414, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_24326_in_dense_24404)
                __frontier_24326_use_dense_24414 = glam_release!(__frontier_24326_use_dense_24414, glam_args)
            end
        else
            _frontier_in_dense_24360 = glam_release!(_frontier_in_dense_24360, glam_args)
            _init_arg_24348 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_fd701c9274e242228c3adfc2712def85(d, H, frontier, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, S, W, bc_update, paths, unvisited, upd, _init_arg_24348, finch_size(frontier, 0), finch_size(frontier, 1))
            _init_arg_24348 = glam_release!(_init_arg_24348, glam_args)
            if _unvisited_in_dense_24372[]
                _unvisited_in_dense_24372 = glam_release!(_unvisited_in_dense_24372, glam_args)
                _unvisited_stored_24388 = glam_nnz(unvisited, _unvisited_nnz_count_24373, 0)
                _unvisited_stored_24389 = glam_nnz(unvisited, _unvisited_nnz_count_24373, 1)
                _unvisited_est_24390 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_24387 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_use_dense_24387, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_657e76522c174399aae0c169a0fc03af(_unvisited_stored_24388, _unvisited_stored_24389, unvisited, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_est_24390, _unvisited_use_dense_24387)
                _unvisited_est_24390 = glam_release!(_unvisited_est_24390, glam_args)
                _unvisited_stored_24388 = glam_release!(_unvisited_stored_24388, glam_args)
                _unvisited_stored_24389 = glam_release!(_unvisited_stored_24389, glam_args)
                if _unvisited_use_dense_24387[]
                    _unvisited_nnz_delta_26847 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _unvisited_nnz_count_24373, ) = kernel_a75a7d7d32b24d9e93e9fe38972e2995(paths, frontier, unvisited, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, G, H, S, W, bc_update, d, upd, _unvisited_nnz_count_24373, _unvisited_nnz_delta_26847, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_nnz_delta_26847 = glam_release!(_unvisited_nnz_delta_26847, glam_args)
                    _unvisited_use_dense_24387 = glam_release!(_unvisited_use_dense_24387, glam_args)
                    _unvisited_stored_24391 = glam_nnz(unvisited, _unvisited_nnz_count_24373, 0)
                    _unvisited_stored_24392 = glam_nnz(unvisited, _unvisited_nnz_count_24373, 1)
                    _unvisited_use_dense_24387 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_24393 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_to_sparse_24393, _unvisited_use_dense_24387, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_473850ecd19c47d4aa6cbaa864e599ac(_unvisited_stored_24391, _unvisited_stored_24392, unvisited, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_use_dense_24387, _unvisited_to_sparse_24393)
                    _unvisited_stored_24391 = glam_release!(_unvisited_stored_24391, glam_args)
                    _unvisited_stored_24392 = glam_release!(_unvisited_stored_24392, glam_args)
                    if _unvisited_to_sparse_24393[]
                        _unvisited_to_sparse_24393 = glam_release!(_unvisited_to_sparse_24393, glam_args)
                        _unvisited_alt_24369 = glam_release!(_unvisited_alt_24369, glam_args)
                        _unvisited_alt_24369 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_use_dense_24387, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_8592fe6244374d5b85002da553b41354(unvisited, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_use_dense_24387, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_alt_24369, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_24393 = glam_release!(_unvisited_to_sparse_24393, glam_args)
                    end
                else
                    _unvisited_alt_24369 = glam_release!(_unvisited_alt_24369, glam_args)
                    _unvisited_alt_24369 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(paths, 0), finch_size(paths, 1), ))
                    (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_use_dense_24387, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_f7fb47ae5bd74006847e0c37a0036a51(paths, frontier, unvisited, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_use_dense_24387, G, H, S, W, bc_update, d, upd, _unvisited_alt_24369, finch_size(paths, 0), finch_size(paths, 1))
                end
            else
                _unvisited_in_dense_24372 = glam_release!(_unvisited_in_dense_24372, glam_args)
                __unvisited_alt_24369_stored_24394 = glam_dimension_size(_unvisited_alt_24369, 0)
                __unvisited_alt_24369_stored_24395 = glam_dimension_size(_unvisited_alt_24369, 1)
                _unvisited_est_24396 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_24387 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_use_dense_24387, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_657e76522c174399aae0c169a0fc03af(__unvisited_alt_24369_stored_24394, __unvisited_alt_24369_stored_24395, unvisited, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_est_24396, _unvisited_use_dense_24387)
                __unvisited_alt_24369_stored_24394 = glam_release!(__unvisited_alt_24369_stored_24394, glam_args)
                __unvisited_alt_24369_stored_24395 = glam_release!(__unvisited_alt_24369_stored_24395, glam_args)
                _unvisited_est_24396 = glam_release!(_unvisited_est_24396, glam_args)
                if _unvisited_use_dense_24387[]
                    _unvisited_nnz_count_24373 = glam_release!(_unvisited_nnz_count_24373, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(paths, 0), finch_size(paths, 1), ))
                    _unvisited_nnz_count_24373 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _unvisited_nnz_count_24373, ) = kernel_e2fe96b1647146aebc0d27d723e418a9(paths, frontier, _unvisited_alt_24369, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, G, H, S, W, bc_update, d, upd, unvisited, _unvisited_nnz_count_24373, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_use_dense_24387 = glam_release!(_unvisited_use_dense_24387, glam_args)
                    _unvisited_stored_24397 = glam_nnz(unvisited, _unvisited_nnz_count_24373, 0)
                    _unvisited_stored_24398 = glam_nnz(unvisited, _unvisited_nnz_count_24373, 1)
                    _unvisited_use_dense_24387 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_24399 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_to_sparse_24399, _unvisited_use_dense_24387, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_473850ecd19c47d4aa6cbaa864e599ac(_unvisited_stored_24397, _unvisited_stored_24398, unvisited, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_use_dense_24387, _unvisited_to_sparse_24399)
                    _unvisited_stored_24397 = glam_release!(_unvisited_stored_24397, glam_args)
                    _unvisited_stored_24398 = glam_release!(_unvisited_stored_24398, glam_args)
                    if _unvisited_to_sparse_24399[]
                        _unvisited_to_sparse_24399 = glam_release!(_unvisited_to_sparse_24399, glam_args)
                        _unvisited_alt_24369 = glam_release!(_unvisited_alt_24369, glam_args)
                        _unvisited_alt_24369 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_use_dense_24387, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_8592fe6244374d5b85002da553b41354(unvisited, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_use_dense_24387, G, H, S, W, bc_update, d, frontier, paths, upd, _unvisited_alt_24369, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_24399 = glam_release!(_unvisited_to_sparse_24399, glam_args)
                    end
                else
                    (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_use_dense_24387, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_b446c14346474c85821eda47d7faafb7(paths, frontier, _unvisited_alt_24369, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_use_dense_24387, G, H, S, W, bc_update, d, unvisited, upd, finch_size(paths, 0), finch_size(paths, 1))
                end
            end
            _unvisited_in_dense_24372 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, _unvisited_use_dense_24387, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_d6c424ce3eca4e53a7d62129b04a251f(_unvisited_use_dense_24387, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _unvisited_in_dense_24372)
            if _unvisited_use_dense_24387[]
                _unvisited_use_dense_24387 = glam_release!(_unvisited_use_dense_24387, glam_args)
                _frontier_stored_24422 = glam_dimension_size(frontier, 0)
                _unvisited_stored_24423 = glam_nnz(unvisited, _unvisited_nnz_count_24373, 0)
                _frontier_stored_24424 = glam_dimension_size(frontier, 1)
                _unvisited_stored_24426 = glam_nnz(unvisited, _unvisited_nnz_count_24373, 1)
                __frontier_24326_est_24427 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_24326_use_dense_24421 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24326_alt_24401, __frontier_24326_use_dense_24421, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_685ad00b50884213a3f7b51717d6f4db(_frontier_stored_24422, _unvisited_stored_24423, _frontier_stored_24424, G, _G_stored_24425, _unvisited_stored_24426, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_24326_est_24427, __frontier_24326_use_dense_24421)
                __frontier_24326_est_24427 = glam_release!(__frontier_24326_est_24427, glam_args)
                _frontier_stored_24422 = glam_release!(_frontier_stored_24422, glam_args)
                _frontier_stored_24424 = glam_release!(_frontier_stored_24424, glam_args)
                _unvisited_stored_24423 = glam_release!(_unvisited_stored_24423, glam_args)
                _unvisited_stored_24426 = glam_release!(_unvisited_stored_24426, glam_args)
                if __frontier_24326_use_dense_24421[]
                    ___frontier_24326_alt_24401_nnz_count_24405 = glam_release!(___frontier_24326_alt_24401_nnz_count_24405, glam_args)
                    __frontier_24326_alt_24401 = glam_release!(__frontier_24326_alt_24401, glam_args)
                    __frontier_24326_alt_24401 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_24326_alt_24401_nnz_count_24405 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ___frontier_24326_alt_24401_nnz_count_24405, ) = kernel_8acd54a464454defb7f21cf2803ad6e2(frontier, G, unvisited, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, H, S, W, bc_update, d, paths, upd, __frontier_24326_alt_24401, ___frontier_24326_alt_24401_nnz_count_24405, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    __frontier_24326_use_dense_24421 = glam_release!(__frontier_24326_use_dense_24421, glam_args)
                    ___frontier_24326_alt_24401_stored_24428 = glam_nnz(__frontier_24326_alt_24401, ___frontier_24326_alt_24401_nnz_count_24405, 0)
                    ___frontier_24326_alt_24401_stored_24429 = glam_nnz(__frontier_24326_alt_24401, ___frontier_24326_alt_24401_nnz_count_24405, 1)
                    __frontier_24326_use_dense_24421 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_24326_to_sparse_24430 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_24326_alt_24401, __frontier_24326_to_sparse_24430, __frontier_24326_use_dense_24421, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_9043c0e876754693b4a54b7b4a057cd5(___frontier_24326_alt_24401_stored_24428, ___frontier_24326_alt_24401_stored_24429, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_24326_use_dense_24421, __frontier_24326_to_sparse_24430)
                    ___frontier_24326_alt_24401_stored_24428 = glam_release!(___frontier_24326_alt_24401_stored_24428, glam_args)
                    ___frontier_24326_alt_24401_stored_24429 = glam_release!(___frontier_24326_alt_24401_stored_24429, glam_args)
                    if __frontier_24326_to_sparse_24430[]
                        __frontier_24326_to_sparse_24430 = glam_release!(__frontier_24326_to_sparse_24430, glam_args)
                        _frontier_24326 = glam_release!(_frontier_24326, glam_args)
                        _frontier_24326 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_24326_alt_24401, 0), finch_size(__frontier_24326_alt_24401, 1), ))
                        (__frontier_24326_alt_24401, __frontier_24326_use_dense_24421, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_b8f748a1d20c4d8cac078fe09410e08c(__frontier_24326_alt_24401, __frontier_24326_use_dense_24421, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_24326, finch_size(__frontier_24326_alt_24401, 0), finch_size(__frontier_24326_alt_24401, 1))
                    else
                        __frontier_24326_to_sparse_24430 = glam_release!(__frontier_24326_to_sparse_24430, glam_args)
                    end
                else
                    _frontier_24326 = glam_release!(_frontier_24326, glam_args)
                    _frontier_24326 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_24326_alt_24401, __frontier_24326_use_dense_24421, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_49a26332d44f49129caf7c1c3389768f(frontier, G, unvisited, __frontier_24326_alt_24401, __frontier_24326_use_dense_24421, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, H, S, W, bc_update, d, paths, upd, _frontier_24326, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_24326_in_dense_24404 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_331261820b544fc786b3d17c5f24f93e(__frontier_24326_use_dense_24421, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_24326_in_dense_24404)
                __frontier_24326_use_dense_24421 = glam_release!(__frontier_24326_use_dense_24421, glam_args)
            else
                _unvisited_use_dense_24387 = glam_release!(_unvisited_use_dense_24387, glam_args)
                _frontier_stored_24432 = glam_dimension_size(frontier, 0)
                _frontier_stored_24433 = glam_dimension_size(frontier, 1)
                __unvisited_alt_24369_stored_24435 = glam_dimension_size(_unvisited_alt_24369, 1)
                __frontier_24326_est_24436 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_24326_use_dense_24431 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24326_alt_24401, __frontier_24326_use_dense_24431, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_ed3ef8cd07d8446f9f132256bbeea1cd(_frontier_stored_24432, _unvisited_alt_24369, _frontier_stored_24433, G, _G_stored_24434, __unvisited_alt_24369_stored_24435, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _frontier_24326, _frontier_alt_24357, _unvisited_in_dense_24372, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_24326_est_24436, __frontier_24326_use_dense_24431)
                __frontier_24326_est_24436 = glam_release!(__frontier_24326_est_24436, glam_args)
                __unvisited_alt_24369_stored_24435 = glam_release!(__unvisited_alt_24369_stored_24435, glam_args)
                _frontier_stored_24432 = glam_release!(_frontier_stored_24432, glam_args)
                _frontier_stored_24433 = glam_release!(_frontier_stored_24433, glam_args)
                if __frontier_24326_use_dense_24431[]
                    ___frontier_24326_alt_24401_nnz_count_24405 = glam_release!(___frontier_24326_alt_24401_nnz_count_24405, glam_args)
                    __frontier_24326_alt_24401 = glam_release!(__frontier_24326_alt_24401, glam_args)
                    __frontier_24326_alt_24401 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_24326_alt_24401_nnz_count_24405 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ___frontier_24326_alt_24401_nnz_count_24405, ) = kernel_450a57c997564d1dade79e71984603bb(frontier, G, _unvisited_alt_24369, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_in_dense_24372, H, S, W, bc_update, d, paths, unvisited, upd, __frontier_24326_alt_24401, ___frontier_24326_alt_24401_nnz_count_24405, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    __frontier_24326_use_dense_24431 = glam_release!(__frontier_24326_use_dense_24431, glam_args)
                    ___frontier_24326_alt_24401_stored_24437 = glam_nnz(__frontier_24326_alt_24401, ___frontier_24326_alt_24401_nnz_count_24405, 0)
                    ___frontier_24326_alt_24401_stored_24438 = glam_nnz(__frontier_24326_alt_24401, ___frontier_24326_alt_24401_nnz_count_24405, 1)
                    __frontier_24326_use_dense_24431 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_24326_to_sparse_24439 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_24326_alt_24401, __frontier_24326_to_sparse_24439, __frontier_24326_use_dense_24431, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_9043c0e876754693b4a54b7b4a057cd5(___frontier_24326_alt_24401_stored_24437, ___frontier_24326_alt_24401_stored_24438, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_24326_use_dense_24431, __frontier_24326_to_sparse_24439)
                    ___frontier_24326_alt_24401_stored_24437 = glam_release!(___frontier_24326_alt_24401_stored_24437, glam_args)
                    ___frontier_24326_alt_24401_stored_24438 = glam_release!(___frontier_24326_alt_24401_stored_24438, glam_args)
                    if __frontier_24326_to_sparse_24439[]
                        __frontier_24326_to_sparse_24439 = glam_release!(__frontier_24326_to_sparse_24439, glam_args)
                        _frontier_24326 = glam_release!(_frontier_24326, glam_args)
                        _frontier_24326 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_24326_alt_24401, 0), finch_size(__frontier_24326_alt_24401, 1), ))
                        (__frontier_24326_alt_24401, __frontier_24326_use_dense_24431, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_b8f748a1d20c4d8cac078fe09410e08c(__frontier_24326_alt_24401, __frontier_24326_use_dense_24431, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_24326, finch_size(__frontier_24326_alt_24401, 0), finch_size(__frontier_24326_alt_24401, 1))
                    else
                        __frontier_24326_to_sparse_24439 = glam_release!(__frontier_24326_to_sparse_24439, glam_args)
                    end
                else
                    _frontier_24326 = glam_release!(_frontier_24326, glam_args)
                    _frontier_24326 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_24326_alt_24401, __frontier_24326_use_dense_24431, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_f1dd03cd9a23499d8e93c815449883c4(frontier, G, _unvisited_alt_24369, __frontier_24326_alt_24401, __frontier_24326_use_dense_24431, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_alt_24357, _unvisited_in_dense_24372, H, S, W, bc_update, d, paths, unvisited, upd, _frontier_24326, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_24326_in_dense_24404 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_331261820b544fc786b3d17c5f24f93e(__frontier_24326_use_dense_24431, __frontier_24326_alt_24401, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_24326_in_dense_24404)
                __frontier_24326_use_dense_24431 = glam_release!(__frontier_24326_use_dense_24431, glam_args)
            end
        end
        if __frontier_24326_in_dense_24404[]
            __frontier_24326_stored_24363 = glam_nnz(__frontier_24326_alt_24401, ___frontier_24326_alt_24401_nnz_count_24405, 0)
            __frontier_24326_stored_24364 = glam_nnz(__frontier_24326_alt_24401, ___frontier_24326_alt_24401_nnz_count_24405, 1)
            _frontier_est_24365 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_24362 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _frontier_use_dense_24362, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_c44ec4672fa74643ba13fa822ee147a3(__frontier_24326_stored_24363, __frontier_24326_stored_24364, _frontier_alt_24357, __frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_est_24365, _frontier_use_dense_24362)
            __frontier_24326_stored_24363 = glam_release!(__frontier_24326_stored_24363, glam_args)
            __frontier_24326_stored_24364 = glam_release!(__frontier_24326_stored_24364, glam_args)
            _frontier_est_24365 = glam_release!(_frontier_est_24365, glam_args)
            if _frontier_use_dense_24362[]
                _frontier_alt_24357 = glam_release!(_frontier_alt_24357, glam_args)
                _frontier_alt_24357 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_24326_alt_24401, 0), finch_size(__frontier_24326_alt_24401, 1), ))
                __frontier_alt_24357_nnz_count_24361 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_alt_24357_nnz_count_24361, ) = kernel_5c0d91549fe24f09bf899a0bd94b4a5f(__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_alt_24357, __frontier_alt_24357_nnz_count_24361, finch_size(__frontier_24326_alt_24401, 0), finch_size(__frontier_24326_alt_24401, 1))
                _frontier_use_dense_24362 = glam_release!(_frontier_use_dense_24362, glam_args)
                __frontier_alt_24357_stored_24366 = glam_nnz(_frontier_alt_24357, __frontier_alt_24357_nnz_count_24361, 0)
                __frontier_alt_24357_stored_24367 = glam_nnz(_frontier_alt_24357, __frontier_alt_24357_nnz_count_24361, 1)
                __frontier_alt_24357_nnz_count_24361 = glam_release!(__frontier_alt_24357_nnz_count_24361, glam_args)
                _frontier_use_dense_24362 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_24368 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _frontier_to_sparse_24368, _frontier_use_dense_24362, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_837130980062436ab6441676b29e8643(__frontier_alt_24357_stored_24366, __frontier_alt_24357_stored_24367, _frontier_alt_24357, __frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_use_dense_24362, _frontier_to_sparse_24368)
                __frontier_alt_24357_stored_24366 = glam_release!(__frontier_alt_24357_stored_24366, glam_args)
                __frontier_alt_24357_stored_24367 = glam_release!(__frontier_alt_24357_stored_24367, glam_args)
                if _frontier_to_sparse_24368[]
                    _frontier_to_sparse_24368 = glam_release!(_frontier_to_sparse_24368, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_24326_alt_24401, 0), finch_size(__frontier_24326_alt_24401, 1), ))
                    (__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _frontier_use_dense_24362, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_45e92ab65ca6417d92f12b1eb034d20d(__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _frontier_use_dense_24362, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, paths, unvisited, upd, frontier, finch_size(__frontier_24326_alt_24401, 0), finch_size(__frontier_24326_alt_24401, 1))
                else
                    _frontier_to_sparse_24368 = glam_release!(_frontier_to_sparse_24368, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_24326_alt_24401, 0), finch_size(__frontier_24326_alt_24401, 1), ))
                (__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _frontier_use_dense_24362, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_45e92ab65ca6417d92f12b1eb034d20d(__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _frontier_use_dense_24362, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, paths, unvisited, upd, frontier, finch_size(__frontier_24326_alt_24401, 0), finch_size(__frontier_24326_alt_24401, 1))
            end
        else
            __frontier_24326_stored_24363 = glam_dimension_size(_frontier_24326, 0)
            __frontier_24326_stored_24364 = glam_dimension_size(_frontier_24326, 1)
            _frontier_est_24365 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_24362 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _frontier_use_dense_24362, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_c44ec4672fa74643ba13fa822ee147a3(__frontier_24326_stored_24363, __frontier_24326_stored_24364, _frontier_alt_24357, __frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_est_24365, _frontier_use_dense_24362)
            __frontier_24326_stored_24363 = glam_release!(__frontier_24326_stored_24363, glam_args)
            __frontier_24326_stored_24364 = glam_release!(__frontier_24326_stored_24364, glam_args)
            _frontier_est_24365 = glam_release!(_frontier_est_24365, glam_args)
            if _frontier_use_dense_24362[]
                _frontier_alt_24357 = glam_release!(_frontier_alt_24357, glam_args)
                _frontier_alt_24357 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_24326, 0), finch_size(_frontier_24326, 1), ))
                __frontier_alt_24357_nnz_count_24361 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, __frontier_alt_24357_nnz_count_24361, ) = kernel_bca2049bf25d4cdea8a180f151a62bff(_frontier_24326, __frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_alt_24357, __frontier_alt_24357_nnz_count_24361, finch_size(_frontier_24326, 0), finch_size(_frontier_24326, 1))
                _frontier_use_dense_24362 = glam_release!(_frontier_use_dense_24362, glam_args)
                __frontier_alt_24357_stored_24366 = glam_nnz(_frontier_alt_24357, __frontier_alt_24357_nnz_count_24361, 0)
                __frontier_alt_24357_stored_24367 = glam_nnz(_frontier_alt_24357, __frontier_alt_24357_nnz_count_24361, 1)
                __frontier_alt_24357_nnz_count_24361 = glam_release!(__frontier_alt_24357_nnz_count_24361, glam_args)
                _frontier_use_dense_24362 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_24368 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _frontier_to_sparse_24368, _frontier_use_dense_24362, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_837130980062436ab6441676b29e8643(__frontier_alt_24357_stored_24366, __frontier_alt_24357_stored_24367, _frontier_alt_24357, __frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_use_dense_24362, _frontier_to_sparse_24368)
                __frontier_alt_24357_stored_24366 = glam_release!(__frontier_alt_24357_stored_24366, glam_args)
                __frontier_alt_24357_stored_24367 = glam_release!(__frontier_alt_24357_stored_24367, glam_args)
                if _frontier_to_sparse_24368[]
                    _frontier_to_sparse_24368 = glam_release!(_frontier_to_sparse_24368, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_24357, 0), finch_size(_frontier_alt_24357, 1), ))
                    (__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _frontier_use_dense_24362, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_f27246644ab74fc48594f2a04608620a(_frontier_alt_24357, __frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_use_dense_24362, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, paths, unvisited, upd, frontier, finch_size(_frontier_alt_24357, 0), finch_size(_frontier_alt_24357, 1))
                else
                    _frontier_to_sparse_24368 = glam_release!(_frontier_to_sparse_24368, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_24326, 0), finch_size(_frontier_24326, 1), ))
                (__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _frontier_use_dense_24362, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_4c870223da6b4be7b20c64116b830323(_frontier_24326, __frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_alt_24357, _frontier_use_dense_24362, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, paths, unvisited, upd, frontier, finch_size(_frontier_24326, 0), finch_size(_frontier_24326, 1))
            end
        end
        _frontier_in_dense_24360 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _frontier_in_dense_24360, _frontier_use_dense_24362, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, ) = kernel_1017ff8d8e8f4e3399564f7b6da77d52(_frontier_use_dense_24362, __frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, _frontier_in_dense_24360)
        if _frontier_use_dense_24362[]
            _frontier_use_dense_24362 = glam_release!(_frontier_use_dense_24362, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _frontier_in_dense_24360, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, ) = kernel_8c7e7119bdab4f5d948f3a211416b063(_frontier_alt_24357, __frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_in_dense_24360, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, paths, unvisited, upd, nonempty, finch_size(_frontier_alt_24357, 0), finch_size(_frontier_alt_24357, 1))
        else
            _frontier_use_dense_24362 = glam_release!(_frontier_use_dense_24362, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _frontier_in_dense_24360, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, frontier, nonempty, paths, unvisited, upd, ) = kernel_751c3d00ccdb44c5a903f7882e715e7f(frontier, __frontier_24326_alt_24401, __frontier_24326_in_dense_24404, _G_stored_24408, _G_stored_24415, _G_stored_24425, _G_stored_24434, _frontier_24326, _frontier_alt_24357, _frontier_in_dense_24360, _unvisited_alt_24369, _unvisited_in_dense_24372, G, H, S, W, bc_update, d, paths, unvisited, upd, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_24326_alt_24401_nnz_count_24405 = glam_release!(___frontier_24326_alt_24401_nnz_count_24405, glam_args)
    __frontier_24326_alt_24401 = glam_release!(__frontier_24326_alt_24401, glam_args)
    _G_stored_24408 = glam_release!(_G_stored_24408, glam_args)
    _G_stored_24415 = glam_release!(_G_stored_24415, glam_args)
    _G_stored_24425 = glam_release!(_G_stored_24425, glam_args)
    _G_stored_24434 = glam_release!(_G_stored_24434, glam_args)
    _frontier_24326 = glam_release!(_frontier_24326, glam_args)
    _frontier_alt_24357 = glam_release!(_frontier_alt_24357, glam_args)
    _unvisited_alt_24369 = glam_release!(_unvisited_alt_24369, glam_args)
    _unvisited_nnz_count_24373 = glam_release!(_unvisited_nnz_count_24373, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_24360[]
        _frontier_in_dense_24360 = glam_release!(_frontier_in_dense_24360, glam_args)
    else
        _frontier_in_dense_24360 = glam_release!(_frontier_in_dense_24360, glam_args)
    end
    _unvisited_in_alt_24400 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_24326_in_dense_24404, _unvisited_in_alt_24400, G, H, S, W, bc_update, d, paths, upd, ) = kernel_29eccb1e91c64273a149fac3d2eafd11(_unvisited_in_dense_24372, __frontier_24326_in_dense_24404, G, H, S, W, bc_update, d, paths, upd, _unvisited_in_alt_24400)
    _unvisited_in_dense_24372 = glam_release!(_unvisited_in_dense_24372, glam_args)
    if _unvisited_in_alt_24400[]
        _unvisited_in_alt_24400 = glam_release!(_unvisited_in_alt_24400, glam_args)
    else
        _unvisited_in_alt_24400 = glam_release!(_unvisited_in_alt_24400, glam_args)
    end
    if __frontier_24326_in_dense_24404[]
        __frontier_24326_in_dense_24404 = glam_release!(__frontier_24326_in_dense_24404, glam_args)
    else
        __frontier_24326_in_dense_24404 = glam_release!(__frontier_24326_in_dense_24404, glam_args)
    end
    _condition_24349 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_24441 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_24442 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_condition_24349, _init_arg_24441, _init_arg_24442, G, H, S, W, bc_update, d, paths, upd, ) = kernel_ff2e8fc28dbc443caab9d981d12f8564(bc_update, d, W, G, H, S, paths, upd, _condition_24349, _init_arg_24441, _init_arg_24442, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _W_alt_24440 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24441[]) * Int(_init_arg_24442[]))), Int(_init_arg_24442[])), Int(_init_arg_24441[])))
    _init_arg_24441 = glam_release!(_init_arg_24441, glam_args)
    _init_arg_24442 = glam_release!(_init_arg_24442, glam_args)
    __W_alt_24440_nnz_count_24444 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_24440_nnz_count_24444 = glam_release!(__W_alt_24440_nnz_count_24444, glam_args)
    _W_in_dense_24443 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_24453 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_24454 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_W_alt_24440, _W_in_dense_24443, _condition_24349, _init_arg_24453, _init_arg_24454, G, H, S, W, bc_update, d, paths, upd, ) = kernel_fdabcef429ba4c3c8356dc5637ce9296(upd, _W_alt_24440, _condition_24349, G, H, S, W, bc_update, d, paths, _W_in_dense_24443, _init_arg_24453, _init_arg_24454)
    _upd_alt_24452 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24453[]) * Int(_init_arg_24454[]))), Int(_init_arg_24454[])), Int(_init_arg_24453[])))
    _init_arg_24453 = glam_release!(_init_arg_24453, glam_args)
    _init_arg_24454 = glam_release!(_init_arg_24454, glam_args)
    __upd_alt_24452_nnz_count_24456 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_24452_nnz_count_24456 = glam_release!(__upd_alt_24452_nnz_count_24456, glam_args)
    _upd_in_dense_24455 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_24440, _W_in_dense_24443, _condition_24349, _upd_alt_24452, _upd_in_dense_24455, G, H, S, W, bc_update, d, paths, upd, ) = kernel_f1dc55bc6a074b74b9b08c147bdb77f5(_W_alt_24440, _W_in_dense_24443, _condition_24349, _upd_alt_24452, G, H, S, W, bc_update, d, paths, upd, _upd_in_dense_24455)
    while _condition_24349[]
        _condition_24349 = glam_release!(_condition_24349, glam_args)
        _init_arg_24350 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _init_arg_24351 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_W_alt_24440, _init_arg_24350, _init_arg_24351, _upd_alt_24452, G, H, S, W, bc_update, d, paths, upd, ) = kernel_c27a32d2c196411eb3a5733545075a3b(H, _W_alt_24440, _upd_alt_24452, G, S, W, bc_update, d, paths, upd, _init_arg_24350, _init_arg_24351)
        _W_in_dense_24443 = glam_release!(_W_in_dense_24443, glam_args)
        _upd_in_dense_24455 = glam_release!(_upd_in_dense_24455, glam_args)
        _H_slice_24324 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_init_arg_24351[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_24350[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_init_arg_24350[])))
        _init_arg_24350 = glam_release!(_init_arg_24350, glam_args)
        _init_arg_24351 = glam_release!(_init_arg_24351, glam_args)
        _init_arg_24352 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_H_slice_24324, _W_alt_24440, _upd_alt_24452, G, H, S, W, bc_update, d, paths, upd, ) = kernel_506c7c3e7a3b4b02a4c2350e530e6bb1(d, _H_slice_24324, H, _W_alt_24440, _upd_alt_24452, G, S, W, bc_update, paths, upd, _init_arg_24352, finch_size(H, 1), finch_size(H, 2))
        _init_arg_24352 = glam_release!(_init_arg_24352, glam_args)
        __H_slice_24324_stored_24446 = glam_dimension_size(_H_slice_24324, 0)
        __H_slice_24324_stored_24447 = glam_dimension_size(_H_slice_24324, 1)
        _W_est_24448 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_24445 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_slice_24324, _W_alt_24440, _W_use_dense_24445, _upd_alt_24452, G, H, S, W, bc_update, d, paths, upd, ) = kernel_c4b4baa6b82e45529bbaff141bcef8b4(__H_slice_24324_stored_24446, __H_slice_24324_stored_24447, _W_alt_24440, _H_slice_24324, _upd_alt_24452, G, H, S, W, bc_update, d, paths, upd, _W_est_24448, _W_use_dense_24445)
        __H_slice_24324_stored_24446 = glam_release!(__H_slice_24324_stored_24446, glam_args)
        __H_slice_24324_stored_24447 = glam_release!(__H_slice_24324_stored_24447, glam_args)
        _W_est_24448 = glam_release!(_W_est_24448, glam_args)
        if _W_use_dense_24445[]
            _W_alt_24440 = glam_release!(_W_alt_24440, glam_args)
            _W_alt_24440 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_24324, 0), finch_size(_H_slice_24324, 1), ))
            __W_alt_24440_nnz_count_24444 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_W_alt_24440, _upd_alt_24452, G, H, S, W, bc_update, d, paths, upd, __W_alt_24440_nnz_count_24444, ) = kernel_0c4cefe136074fb29ddaea51b928d8f7(_H_slice_24324, bc_update, paths, _upd_alt_24452, G, H, S, W, d, upd, _W_alt_24440, __W_alt_24440_nnz_count_24444, finch_size(_H_slice_24324, 0), finch_size(_H_slice_24324, 1))
            _H_slice_24324 = glam_release!(_H_slice_24324, glam_args)
            _W_use_dense_24445 = glam_release!(_W_use_dense_24445, glam_args)
            __W_alt_24440_stored_24449 = glam_nnz(_W_alt_24440, __W_alt_24440_nnz_count_24444, 0)
            __W_alt_24440_stored_24450 = glam_nnz(_W_alt_24440, __W_alt_24440_nnz_count_24444, 1)
            __W_alt_24440_nnz_count_24444 = glam_release!(__W_alt_24440_nnz_count_24444, glam_args)
            _W_use_dense_24445 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_24451 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_24440, _W_to_sparse_24451, _W_use_dense_24445, _upd_alt_24452, G, H, S, W, bc_update, d, paths, upd, ) = kernel_298b941c552b4d398b2a8834528fe550(__W_alt_24440_stored_24449, __W_alt_24440_stored_24450, _W_alt_24440, _upd_alt_24452, G, H, S, W, bc_update, d, paths, upd, _W_use_dense_24445, _W_to_sparse_24451)
            __W_alt_24440_stored_24449 = glam_release!(__W_alt_24440_stored_24449, glam_args)
            __W_alt_24440_stored_24450 = glam_release!(__W_alt_24440_stored_24450, glam_args)
            if _W_to_sparse_24451[]
                _W_to_sparse_24451 = glam_release!(_W_to_sparse_24451, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_W_alt_24440, 0), finch_size(_W_alt_24440, 1), ))
                (_W_alt_24440, _W_use_dense_24445, _upd_alt_24452, G, H, S, W, bc_update, d, paths, upd, ) = kernel_c01c166496964cc98deedd8aa0228181(_W_alt_24440, _W_use_dense_24445, _upd_alt_24452, G, H, S, bc_update, d, paths, upd, W, finch_size(_W_alt_24440, 0), finch_size(_W_alt_24440, 1))
            else
                _W_to_sparse_24451 = glam_release!(_W_to_sparse_24451, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_H_slice_24324, 0), finch_size(_H_slice_24324, 1), ))
            (_W_alt_24440, _W_use_dense_24445, _upd_alt_24452, G, H, S, W, bc_update, d, paths, upd, ) = kernel_0012fcbb2b4b4fc9bdbdccfa7e5611a1(_H_slice_24324, bc_update, paths, _W_alt_24440, _W_use_dense_24445, _upd_alt_24452, G, H, S, d, upd, W, finch_size(_H_slice_24324, 0), finch_size(_H_slice_24324, 1))
            _H_slice_24324 = glam_release!(_H_slice_24324, glam_args)
        end
        _W_in_dense_24443 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_24353 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _init_arg_24354 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_W_alt_24440, _W_in_dense_24443, _W_use_dense_24445, _init_arg_24353, _init_arg_24354, _upd_alt_24452, G, H, S, W, bc_update, d, paths, upd, ) = kernel_e1c7a214927342a0b59ee0456677a636(_W_use_dense_24445, H, _W_alt_24440, _upd_alt_24452, G, S, W, bc_update, d, paths, upd, _W_in_dense_24443, _init_arg_24353, _init_arg_24354)
        _H_slice_24325 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_init_arg_24354[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_24353[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_init_arg_24353[])))
        _init_arg_24353 = glam_release!(_init_arg_24353, glam_args)
        _init_arg_24354 = glam_release!(_init_arg_24354, glam_args)
        _init_arg_24355 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_H_slice_24325, _W_alt_24440, _W_in_dense_24443, _W_use_dense_24445, _upd_alt_24452, G, H, S, W, bc_update, d, paths, upd, ) = kernel_e383492f296744189b567b519111475a(d, _H_slice_24325, H, _W_alt_24440, _W_in_dense_24443, _W_use_dense_24445, _upd_alt_24452, G, S, W, bc_update, paths, upd, _init_arg_24355, finch_size(H, 1), finch_size(H, 2))
        _init_arg_24355 = glam_release!(_init_arg_24355, glam_args)
        if _W_use_dense_24445[]
            _W_use_dense_24445 = glam_release!(_W_use_dense_24445, glam_args)
            __H_slice_24325_stored_24458 = glam_dimension_size(_H_slice_24325, 0)
            __H_slice_24325_stored_24459 = glam_dimension_size(_H_slice_24325, 1)
            _upd_est_24460 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_24457 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_24325, _W_alt_24440, _W_in_dense_24443, _upd_alt_24452, _upd_use_dense_24457, G, H, S, W, bc_update, d, paths, upd, ) = kernel_2513f6d4819444aeabec5e797f43720e(__H_slice_24325_stored_24458, __H_slice_24325_stored_24459, _upd_alt_24452, _H_slice_24325, _W_alt_24440, _W_in_dense_24443, G, H, S, W, bc_update, d, paths, upd, _upd_est_24460, _upd_use_dense_24457)
            __H_slice_24325_stored_24458 = glam_release!(__H_slice_24325_stored_24458, glam_args)
            __H_slice_24325_stored_24459 = glam_release!(__H_slice_24325_stored_24459, glam_args)
            _upd_est_24460 = glam_release!(_upd_est_24460, glam_args)
            if _upd_use_dense_24457[]
                _upd_alt_24452 = glam_release!(_upd_alt_24452, glam_args)
                _upd_alt_24452 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_24325, 0), finch_size(_H_slice_24325, 1), ))
                __upd_alt_24452_nnz_count_24456 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (_W_alt_24440, _W_in_dense_24443, _upd_alt_24452, G, H, S, W, bc_update, d, paths, upd, __upd_alt_24452_nnz_count_24456, ) = kernel_d0a464fed99a430aa6d4df9d13e5e8a9(_H_slice_24325, G, _W_alt_24440, _W_in_dense_24443, H, S, W, bc_update, d, paths, upd, _upd_alt_24452, __upd_alt_24452_nnz_count_24456, finch_size(_H_slice_24325, 0), finch_size(_H_slice_24325, 1), finch_size(G, 1))
                _H_slice_24325 = glam_release!(_H_slice_24325, glam_args)
                _upd_use_dense_24457 = glam_release!(_upd_use_dense_24457, glam_args)
                __upd_alt_24452_stored_24461 = glam_nnz(_upd_alt_24452, __upd_alt_24452_nnz_count_24456, 0)
                __upd_alt_24452_stored_24462 = glam_nnz(_upd_alt_24452, __upd_alt_24452_nnz_count_24456, 1)
                __upd_alt_24452_nnz_count_24456 = glam_release!(__upd_alt_24452_nnz_count_24456, glam_args)
                _upd_use_dense_24457 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_24463 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_24440, _W_in_dense_24443, _upd_alt_24452, _upd_to_sparse_24463, _upd_use_dense_24457, G, H, S, W, bc_update, d, paths, upd, ) = kernel_492cd52f4da948b4a8bdc96640dfb60d(__upd_alt_24452_stored_24461, __upd_alt_24452_stored_24462, _upd_alt_24452, _W_alt_24440, _W_in_dense_24443, G, H, S, W, bc_update, d, paths, upd, _upd_use_dense_24457, _upd_to_sparse_24463)
                __upd_alt_24452_stored_24461 = glam_release!(__upd_alt_24452_stored_24461, glam_args)
                __upd_alt_24452_stored_24462 = glam_release!(__upd_alt_24452_stored_24462, glam_args)
                if _upd_to_sparse_24463[]
                    _upd_to_sparse_24463 = glam_release!(_upd_to_sparse_24463, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_upd_alt_24452, 0), finch_size(_upd_alt_24452, 1), ))
                    (_W_alt_24440, _W_in_dense_24443, _upd_alt_24452, _upd_use_dense_24457, G, H, S, W, bc_update, d, paths, upd, ) = kernel_f974fe7ef3534c828d95fbfced936d2c(_upd_alt_24452, _W_alt_24440, _W_in_dense_24443, _upd_use_dense_24457, G, H, S, W, bc_update, d, paths, upd, finch_size(_upd_alt_24452, 0), finch_size(_upd_alt_24452, 1))
                else
                    _upd_to_sparse_24463 = glam_release!(_upd_to_sparse_24463, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_H_slice_24325, 0), finch_size(_H_slice_24325, 1), ))
                (_W_alt_24440, _W_in_dense_24443, _upd_alt_24452, _upd_use_dense_24457, G, H, S, W, bc_update, d, paths, upd, ) = kernel_89b15656462b4416815bad246a67e496(_H_slice_24325, G, _W_alt_24440, _W_in_dense_24443, _upd_alt_24452, _upd_use_dense_24457, H, S, W, bc_update, d, paths, upd, finch_size(_H_slice_24325, 0), finch_size(_H_slice_24325, 1), finch_size(G, 1))
                _H_slice_24325 = glam_release!(_H_slice_24325, glam_args)
            end
            _upd_in_dense_24455 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_24440, _W_in_dense_24443, _upd_alt_24452, _upd_in_dense_24455, G, H, S, W, bc_update, d, paths, upd, ) = kernel_d4752e64ef4640fd83077bf6770014e2(_upd_use_dense_24457, _W_alt_24440, _W_in_dense_24443, _upd_alt_24452, G, H, S, W, bc_update, d, paths, upd, _upd_in_dense_24455)
            _upd_use_dense_24457 = glam_release!(_upd_use_dense_24457, glam_args)
        else
            _W_use_dense_24445 = glam_release!(_W_use_dense_24445, glam_args)
            __H_slice_24325_stored_24465 = glam_dimension_size(_H_slice_24325, 0)
            __H_slice_24325_stored_24466 = glam_dimension_size(_H_slice_24325, 1)
            _upd_est_24467 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_24464 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_24325, _W_alt_24440, _W_in_dense_24443, _upd_alt_24452, _upd_use_dense_24464, G, H, S, W, bc_update, d, paths, upd, ) = kernel_2513f6d4819444aeabec5e797f43720e(__H_slice_24325_stored_24465, __H_slice_24325_stored_24466, _upd_alt_24452, _H_slice_24325, _W_alt_24440, _W_in_dense_24443, G, H, S, W, bc_update, d, paths, upd, _upd_est_24467, _upd_use_dense_24464)
            __H_slice_24325_stored_24465 = glam_release!(__H_slice_24325_stored_24465, glam_args)
            __H_slice_24325_stored_24466 = glam_release!(__H_slice_24325_stored_24466, glam_args)
            _upd_est_24467 = glam_release!(_upd_est_24467, glam_args)
            if _upd_use_dense_24464[]
                _upd_alt_24452 = glam_release!(_upd_alt_24452, glam_args)
                _upd_alt_24452 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_24325, 0), finch_size(_H_slice_24325, 1), ))
                __upd_alt_24452_nnz_count_24456 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (_W_alt_24440, _W_in_dense_24443, _upd_alt_24452, G, H, S, W, bc_update, d, paths, upd, __upd_alt_24452_nnz_count_24456, ) = kernel_31efe34442fa422cbe1f96d77d98fb5a(_H_slice_24325, G, W, _W_alt_24440, _W_in_dense_24443, H, S, bc_update, d, paths, upd, _upd_alt_24452, __upd_alt_24452_nnz_count_24456, finch_size(_H_slice_24325, 0), finch_size(_H_slice_24325, 1), finch_size(G, 1))
                _H_slice_24325 = glam_release!(_H_slice_24325, glam_args)
                _upd_use_dense_24464 = glam_release!(_upd_use_dense_24464, glam_args)
                __upd_alt_24452_stored_24468 = glam_nnz(_upd_alt_24452, __upd_alt_24452_nnz_count_24456, 0)
                __upd_alt_24452_stored_24469 = glam_nnz(_upd_alt_24452, __upd_alt_24452_nnz_count_24456, 1)
                __upd_alt_24452_nnz_count_24456 = glam_release!(__upd_alt_24452_nnz_count_24456, glam_args)
                _upd_use_dense_24464 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_24470 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_24440, _W_in_dense_24443, _upd_alt_24452, _upd_to_sparse_24470, _upd_use_dense_24464, G, H, S, W, bc_update, d, paths, upd, ) = kernel_492cd52f4da948b4a8bdc96640dfb60d(__upd_alt_24452_stored_24468, __upd_alt_24452_stored_24469, _upd_alt_24452, _W_alt_24440, _W_in_dense_24443, G, H, S, W, bc_update, d, paths, upd, _upd_use_dense_24464, _upd_to_sparse_24470)
                __upd_alt_24452_stored_24468 = glam_release!(__upd_alt_24452_stored_24468, glam_args)
                __upd_alt_24452_stored_24469 = glam_release!(__upd_alt_24452_stored_24469, glam_args)
                if _upd_to_sparse_24470[]
                    _upd_to_sparse_24470 = glam_release!(_upd_to_sparse_24470, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_upd_alt_24452, 0), finch_size(_upd_alt_24452, 1), ))
                    (_W_alt_24440, _W_in_dense_24443, _upd_alt_24452, _upd_use_dense_24464, G, H, S, W, bc_update, d, paths, upd, ) = kernel_f974fe7ef3534c828d95fbfced936d2c(_upd_alt_24452, _W_alt_24440, _W_in_dense_24443, _upd_use_dense_24464, G, H, S, W, bc_update, d, paths, upd, finch_size(_upd_alt_24452, 0), finch_size(_upd_alt_24452, 1))
                else
                    _upd_to_sparse_24470 = glam_release!(_upd_to_sparse_24470, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_H_slice_24325, 0), finch_size(_H_slice_24325, 1), ))
                (_W_alt_24440, _W_in_dense_24443, _upd_alt_24452, _upd_use_dense_24464, G, H, S, W, bc_update, d, paths, upd, ) = kernel_88fc5d398c584d9082b33797c52071dc(_H_slice_24325, G, W, _W_alt_24440, _W_in_dense_24443, _upd_alt_24452, _upd_use_dense_24464, H, S, bc_update, d, paths, upd, finch_size(_H_slice_24325, 0), finch_size(_H_slice_24325, 1), finch_size(G, 1))
                _H_slice_24325 = glam_release!(_H_slice_24325, glam_args)
            end
            _upd_in_dense_24455 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_24440, _W_in_dense_24443, _upd_alt_24452, _upd_in_dense_24455, G, H, S, W, bc_update, d, paths, upd, ) = kernel_d4752e64ef4640fd83077bf6770014e2(_upd_use_dense_24464, _W_alt_24440, _W_in_dense_24443, _upd_alt_24452, G, H, S, W, bc_update, d, paths, upd, _upd_in_dense_24455)
            _upd_use_dense_24464 = glam_release!(_upd_use_dense_24464, glam_args)
        end
        if _upd_in_dense_24455[]
            (_W_alt_24440, _W_in_dense_24443, _upd_alt_24452, _upd_in_dense_24455, G, H, S, W, bc_update, d, paths, upd, ) = kernel_ac5f8dc8392042b29f7641e2c9573441(bc_update, _upd_alt_24452, paths, _W_alt_24440, _W_in_dense_24443, _upd_in_dense_24455, G, H, S, W, d, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_24440, _W_in_dense_24443, _upd_alt_24452, _upd_in_dense_24455, G, H, S, W, bc_update, d, paths, upd, ) = kernel_28dd01f9f7f04bc7a5cb998f8c1969b8(bc_update, upd, paths, _W_alt_24440, _W_in_dense_24443, _upd_alt_24452, _upd_in_dense_24455, G, H, S, W, d, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_24328 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_24349 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_24440, _W_in_dense_24443, _condition_24349, _upd_alt_24452, _upd_in_dense_24455, G, H, S, W, bc_update, d, paths, upd, ) = kernel_0720a7b1416b43cfa8a77c6a956cad17(d, _W_alt_24440, _W_in_dense_24443, _upd_alt_24452, _upd_in_dense_24455, G, H, S, W, bc_update, paths, upd, _d_24328, _condition_24349)
    end
    _condition_24349 = glam_release!(_condition_24349, glam_args)
    _W_alt_24440 = glam_release!(_W_alt_24440, glam_args)
    _upd_alt_24452 = glam_release!(_upd_alt_24452, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_24443[]
        _W_in_dense_24443 = glam_release!(_W_in_dense_24443, glam_args)
    else
        _W_in_dense_24443 = glam_release!(_W_in_dense_24443, glam_args)
    end
    if _upd_in_dense_24455[]
        _upd_in_dense_24455 = glam_release!(_upd_in_dense_24455, glam_args)
    else
        _upd_in_dense_24455 = glam_release!(_upd_in_dense_24455, glam_args)
    end
    ns = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_24327 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_b8839648bd2848d79192fcd4803f6e57(S, bc_update, ns, centrality, _centrality_24327, finch_size(bc_update, 0), finch_size(bc_update, 1))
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
