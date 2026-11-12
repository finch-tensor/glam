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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#2880 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: G, frontier, level, level_idx, nonempty, unvisited, #unvisited_nnz_count#2880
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
    Finch.@finch_kernel function kernel_adede48bcf564e55879d87ab7dfb5664_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v9)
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

function kernel_adede48bcf564e55879d87ab7dfb5664(v0, v1, v2, v3, v4, v5, v6, v7, v9)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_adede48bcf564e55879d87ab7dfb5664_scalars(v0, glam_s_v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v9)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2868 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, #G_T#2855, #G_stored#2858, #frontier#2852, #frontier_alt#2866, #frontier_in_dense#2868, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_5a3c9768d4364c1c8a6e6ab684e83661_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := false
        return v0,v1,v2,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_5a3c9768d4364c1c8a6e6ab684e83661(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_5a3c9768d4364c1c8a6e6ab684e83661_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 2
# arguments: ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2868 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, #G_T#2855, #G_stored#2858, #frontier#2852, #frontier_alt#2866, #frontier_in_dense#2868, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_e701fcff486349a6906900216ecb5567_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := true
        return v0,v1,v2,v3,v4,v5,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_e701fcff486349a6906900216ecb5567(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_e701fcff486349a6906900216ecb5567_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 3
# arguments: ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2868 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #frontier#2852, #frontier_alt#2866, #frontier_in_dense#2868, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_f536ddf7d8c74564a17669fe9f321b40_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := false
        return v0,v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_f536ddf7d8c74564a17669fe9f321b40(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_f536ddf7d8c74564a17669fe9f321b40_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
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
# arguments: #unvisited_stored#2884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2866_size#2883 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#2882 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#2885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2881 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_use_dense#2881, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_ac7b5e4dbf44475d82d00e5b25dcd9fc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min(min(v0[],max(v1[],1)),v2[])
        v24[] := (v23[] > (0.04 * v2[]))
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v24,v18,v19,v20,v21,v22
    end
end)

function kernel_ac7b5e4dbf44475d82d00e5b25dcd9fc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_ac7b5e4dbf44475d82d00e5b25dcd9fc_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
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
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#2880 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#3253 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2880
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
    Finch.@finch_kernel function kernel_9a3d1713f7934869bcb7663a56e9e8c9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

function kernel_9a3d1713f7934869bcb7663a56e9e8c9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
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
    glam_results = kernel_9a3d1713f7934869bcb7663a56e9e8c9_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, glam_s_v21, v22)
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
# arguments: #unvisited_stored#2886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2887 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2881 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2888 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_to_sparse#2888, #unvisited_use_dense#2881, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_66725447cc584ff7881f9a67c7b15f82_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := (v0[] > (0.04 * v1[]))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v23,v22,v17,v18,v19,v20,v21
    end
end)

function kernel_66725447cc584ff7881f9a67c7b15f82(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_66725447cc584ff7881f9a67c7b15f82_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2881 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_use_dense#2881, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_476de76bc049456c833aac0f8f88afac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

function kernel_476de76bc049456c833aac0f8f88afac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_476de76bc049456c833aac0f8f88afac_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21)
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
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2881 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_use_dense#2881, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_0f6a3649584f4f4496274cab74035813_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

function kernel_0f6a3649584f4f4496274cab74035813(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_0f6a3649584f4f4496274cab74035813_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21)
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
# arguments: ##unvisited_alt#2877_stored#2890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2866_size#2883 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#2889 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#2891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2881 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_use_dense#2881, G, frontier, level, level_idx, unvisited
# reuses kernel_ac7b5e4dbf44475d82d00e5b25dcd9fc

# block kernel 10
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#2880 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2880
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
    Finch.@finch_kernel function kernel_ef7c236455074729b2683ce7548ae724_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

function kernel_ef7c236455074729b2683ce7548ae724(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_ef7c236455074729b2683ce7548ae724_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21)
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
# arguments: #unvisited_stored#2892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2893 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2881 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2894 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_to_sparse#2894, #unvisited_use_dense#2881, G, frontier, level, level_idx, unvisited
# reuses kernel_66725447cc584ff7881f9a67c7b15f82

# block kernel 12
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2881 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_use_dense#2881, G, frontier, level, level_idx, unvisited
# reuses kernel_476de76bc049456c833aac0f8f88afac

# block kernel 13
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2881 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_use_dense#2881, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_b64939a470284793a033533cd556d3be_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v32 = 1:v21
            let v33 = v1[v32]
                v0[v32] |= (v33 * v2[])
                v3[v32] &= !(v33)
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v1,v3,v17,v18,v19,v0,v2,v20
    end
end)

function kernel_b64939a470284793a033533cd556d3be(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_b64939a470284793a033533cd556d3be_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21)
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
# arguments: #unvisited_use_dense#2881 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, #unvisited_use_dense#2881, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_931cc7b3baec49c9a005e405b9beb924_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v0,v16,v17,v18,v19,v20
    end
end)

function kernel_931cc7b3baec49c9a005e405b9beb924(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_931cc7b3baec49c9a005e405b9beb924_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21)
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
# arguments: #frontier_stored#2856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2857 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_size#2860 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2862 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2863 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2865 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #push_pull_condition#2865, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_58abe113fd984057908479579e1bd58b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v26[] := (max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1))
        v27[] := (max(min(v4[],v3[]),1) * max(min(min(v0[],v5[]),(v6[] / max(max(v0[],v5[]),1))),1))
        v28[] := (v26[] <= v27[])
        return v5,v7,v8,v9,v10,v11,v12,v2,v13,v14,v15,v16,v17,v18,v28,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_58abe113fd984057908479579e1bd58b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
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
    glam_results = kernel_58abe113fd984057908479579e1bd58b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, glam_s_v24, v25, glam_s_v26, glam_s_v27, glam_s_v28)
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
# arguments: ##frontier_alt#2866_size#2919 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#2920 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2852_alt#2913_size#2918 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_est#2923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_use_dense#2917 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2917, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_a1335ef2025546d19bde71871f100644_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v26,v11,v12,v2,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

function kernel_a1335ef2025546d19bde71871f100644(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_results = kernel_a1335ef2025546d19bde71871f100644_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26)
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
# arguments: #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2852_alt#2913_nnz_count#2916 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited, ###frontier#2852_alt#2913_nnz_count#2916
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
    Finch.@finch_kernel function kernel_38fa9fa7964c409e82e9ea6bd319b4a8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_38fa9fa7964c409e82e9ea6bd319b4a8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_38fa9fa7964c409e82e9ea6bd319b4a8_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v24)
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
# arguments: ###frontier#2852_alt#2913_stored#2924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2852_alt#2913_size#2925 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_use_dense#2917 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2852_to_sparse#2926 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_to_sparse#2926, ##frontier#2852_use_dense#2917, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_1272f5e6eebc497fbf7983d6053178f3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := (v0[] > (0.04 * v1[]))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !(v23[])
        return v2,v3,v4,v5,v6,v7,v24,v23,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

function kernel_1272f5e6eebc497fbf7983d6053178f3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_1272f5e6eebc497fbf7983d6053178f3_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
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
# arguments: ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_use_dense#2917 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2917, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_668b8da0294c448487f8e89683e14633_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

function kernel_668b8da0294c448487f8e89683e14633(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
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
    glam_results = kernel_668b8da0294c448487f8e89683e14633_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22)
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
# arguments: #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_use_dense#2917 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2917, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_f5189d8685b24ad2930763dfec316142_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_f5189d8685b24ad2930763dfec316142(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_f5189d8685b24ad2930763dfec316142_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v24)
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
# arguments: ##frontier#2852_use_dense#2917 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_9d8acf3f25be4005907c0100096d89ef_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v22,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_9d8acf3f25be4005907c0100096d89ef(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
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
    glam_results = kernel_9d8acf3f25be4005907c0100096d89ef_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22)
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
# arguments: ##G_T#2855_size#2929 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#2930 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2866_size#2931 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2852_alt#2913_size#2928 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_est#2933 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_use_dense#2927 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2927, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_d1aece079667494cbdc12c346f49e72e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(min(v2[],v3[]),(v2[] / max(max(v2[],v3[]),1))),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v3,v6,v7,v8,v9,v26,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

function kernel_d1aece079667494cbdc12c346f49e72e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_results = kernel_d1aece079667494cbdc12c346f49e72e_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26)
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
# arguments: #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2852_alt#2913_nnz_count#2916 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#4252 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited, ###frontier#2852_alt#2913_nnz_count#2916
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
    Finch.@finch_kernel function kernel_c4369a30f90e4cb38ea9b60dc1e7b29d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_c4369a30f90e4cb38ea9b60dc1e7b29d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_c4369a30f90e4cb38ea9b60dc1e7b29d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24)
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
# arguments: ###frontier#2852_alt#2913_stored#2934 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2852_alt#2913_size#2935 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_use_dense#2927 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2852_to_sparse#2936 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_to_sparse#2936, ##frontier#2852_use_dense#2927, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_1272f5e6eebc497fbf7983d6053178f3

# block kernel 25
# arguments: ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_use_dense#2927 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2927, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_668b8da0294c448487f8e89683e14633

# block kernel 26
# arguments: #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_use_dense#2927 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#4312 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2927, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_04e221ff9aa54eeabb2ad73d49564e4c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_04e221ff9aa54eeabb2ad73d49564e4c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_04e221ff9aa54eeabb2ad73d49564e4c_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, v24)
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
# arguments: ##frontier#2852_use_dense#2927 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_9d8acf3f25be4005907c0100096d89ef

# block kernel 28
# arguments: #frontier_stored#2856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2857 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_size#2860 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2862 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2863 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2865 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #push_pull_condition#2865, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_58abe113fd984057908479579e1bd58b

# block kernel 29
# arguments: ##frontier_alt#2866_size#2939 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#2940 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#2877_stored#2942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2852_alt#2913_size#2938 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_est#2943 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_use_dense#2937 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2937, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_335f5a1886f046b292ad5fea01680db5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v26,v11,v12,v13,v2,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

function kernel_335f5a1886f046b292ad5fea01680db5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_results = kernel_335f5a1886f046b292ad5fea01680db5_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26)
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
# arguments: #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2852_alt#2913_nnz_count#2916 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited, ###frontier#2852_alt#2913_nnz_count#2916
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
    Finch.@finch_kernel function kernel_1ea80d53860c4118b82846329a4cc0fc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_1ea80d53860c4118b82846329a4cc0fc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_1ea80d53860c4118b82846329a4cc0fc_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v24)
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
# arguments: ###frontier#2852_alt#2913_stored#2944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2852_alt#2913_size#2945 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_use_dense#2937 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2852_to_sparse#2946 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_to_sparse#2946, ##frontier#2852_use_dense#2937, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_1272f5e6eebc497fbf7983d6053178f3

# block kernel 32
# arguments: ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_use_dense#2937 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2937, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_668b8da0294c448487f8e89683e14633

# block kernel 33
# arguments: #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_use_dense#2937 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2937, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_c62f455c1c6442769fe480ec3cc0d4d4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_c62f455c1c6442769fe480ec3cc0d4d4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_c62f455c1c6442769fe480ec3cc0d4d4_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, v20, v21, v22, v24)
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
# arguments: ##frontier#2852_use_dense#2937 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_9d8acf3f25be4005907c0100096d89ef

# block kernel 35
# arguments: ##G_T#2855_size#2949 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#2877_stored#2950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2866_size#2951 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2852_alt#2913_size#2948 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_est#2953 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_use_dense#2947 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2947, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_a2b46af00b044863a9360480309f2a69_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(min(v2[],v3[]),(v2[] / max(max(v2[],v3[]),1))),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v3,v7,v8,v9,v26,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

function kernel_a2b46af00b044863a9360480309f2a69(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_results = kernel_a2b46af00b044863a9360480309f2a69_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26)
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
# arguments: #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2852_alt#2913_nnz_count#2916 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#5034 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited, ###frontier#2852_alt#2913_nnz_count#2916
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
    Finch.@finch_kernel function kernel_c478f9a684d94127b006fac886efd4c6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_c478f9a684d94127b006fac886efd4c6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_c478f9a684d94127b006fac886efd4c6_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v23, v24)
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
# arguments: ###frontier#2852_alt#2913_stored#2954 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2852_alt#2913_size#2955 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_use_dense#2947 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2852_to_sparse#2956 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_to_sparse#2956, ##frontier#2852_use_dense#2947, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_1272f5e6eebc497fbf7983d6053178f3

# block kernel 38
# arguments: ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_use_dense#2947 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2947, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_668b8da0294c448487f8e89683e14633

# block kernel 39
# arguments: #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_use_dense#2947 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#5094 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2947, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_ab38a939b0c347c9ac3a2e22c791b18a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_ab38a939b0c347c9ac3a2e22c791b18a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_ab38a939b0c347c9ac3a2e22c791b18a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, v23, v24)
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
# arguments: ##frontier#2852_use_dense#2947 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_9d8acf3f25be4005907c0100096d89ef

# block kernel 41
# arguments: #frontier_size#2897 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#2898 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_size#2896 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_negated#2899 :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #frontier_negated#2899, #unvisited_alt#2877, #unvisited_size#2896, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_c792e5d7daa9439eaeada042aff74410_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v23[] := (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v23,v16,v17,v18,v19,v20,v21,v22
    end
end)

function kernel_c792e5d7daa9439eaeada042aff74410(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_c792e5d7daa9439eaeada042aff74410_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23)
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
# arguments: #unvisited_stored#2900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_negated#2899 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2896 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#2901 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2895 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_use_dense#2895, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_0351ac20003a488bbb53d068eed88b90_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min(min(v0[],max(v1[],1)),v2[])
        v24[] := (v23[] > (0.04 * v2[]))
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v24,v18,v19,v20,v21,v22
    end
end)

function kernel_0351ac20003a488bbb53d068eed88b90(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_0351ac20003a488bbb53d068eed88b90_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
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
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#2880 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#5503 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2880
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
    Finch.@finch_kernel function kernel_9bfb109cb6b1477194074fdcb6a189ba_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

function kernel_9bfb109cb6b1477194074fdcb6a189ba(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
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
    glam_results = kernel_9bfb109cb6b1477194074fdcb6a189ba_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, glam_s_v21, v22)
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
# arguments: #unvisited_stored#2902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2903 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2895 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2904 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_to_sparse#2904, #unvisited_use_dense#2895, G, frontier, level, level_idx, unvisited
# reuses kernel_66725447cc584ff7881f9a67c7b15f82

# block kernel 45
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2895 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_use_dense#2895, G, frontier, level, level_idx, unvisited
# reuses kernel_476de76bc049456c833aac0f8f88afac

# block kernel 46
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2895 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_use_dense#2895, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_be0cf6854f31421ea86dd0f835c11e75_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

function kernel_be0cf6854f31421ea86dd0f835c11e75(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_be0cf6854f31421ea86dd0f835c11e75_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, v21)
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
# arguments: #frontier_size#2897 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#2898 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_size#2905 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_negated#2906 :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #frontier_negated#2906, #unvisited_alt#2877, #unvisited_size#2905, G, frontier, level, level_idx, unvisited
# reuses kernel_c792e5d7daa9439eaeada042aff74410

# block kernel 48
# arguments: ##unvisited_alt#2877_stored#2907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_negated#2906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2905 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#2908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2895 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_use_dense#2895, G, frontier, level, level_idx, unvisited
# reuses kernel_0351ac20003a488bbb53d068eed88b90

# block kernel 49
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#2880 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2880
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
    Finch.@finch_kernel function kernel_6b9c36a3a2ae49618c33b1d5232924f6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

function kernel_6b9c36a3a2ae49618c33b1d5232924f6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_6b9c36a3a2ae49618c33b1d5232924f6_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21)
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
# arguments: #unvisited_stored#2909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2910 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2895 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2911 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_to_sparse#2911, #unvisited_use_dense#2895, G, frontier, level, level_idx, unvisited
# reuses kernel_66725447cc584ff7881f9a67c7b15f82

# block kernel 51
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2895 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_use_dense#2895, G, frontier, level, level_idx, unvisited
# reuses kernel_476de76bc049456c833aac0f8f88afac

# block kernel 52
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2895 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_use_dense#2895, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_84564ee271f34f6ba4cb901188f61f19_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v32 = 1:v21
            let v33 = v1[v32]
                v0[v32] |= (v33 * v2[])
                v3[v32] &= !(v33)
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v3,v18,v19,v1,v0,v2,v20
    end
end)

function kernel_84564ee271f34f6ba4cb901188f61f19(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_84564ee271f34f6ba4cb901188f61f19_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, v21)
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
# arguments: #unvisited_use_dense#2895 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, #unvisited_use_dense#2895, G, frontier, level, level_idx, unvisited
# reuses kernel_931cc7b3baec49c9a005e405b9beb924

# block kernel 54
# arguments: #frontier_stored#2856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2857 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_size#2860 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2862 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2863 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2865 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #push_pull_condition#2865, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_58abe113fd984057908479579e1bd58b

# block kernel 55
# arguments: #frontier_stored#2959 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2960 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2852_alt#2913_size#2958 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_est#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_use_dense#2957 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2957, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_b262b71f9014413db2bd3a8b97931a8d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v26,v11,v12,v13,v14,v2,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

function kernel_b262b71f9014413db2bd3a8b97931a8d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_results = kernel_b262b71f9014413db2bd3a8b97931a8d_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2852_alt#2913_nnz_count#2916 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited, ###frontier#2852_alt#2913_nnz_count#2916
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
    Finch.@finch_kernel function kernel_f7b7cac85d364b5c80a6a011040e717a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_f7b7cac85d364b5c80a6a011040e717a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_f7b7cac85d364b5c80a6a011040e717a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, glam_s_v19, v20, glam_s_v21, v22, v24)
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
# arguments: ###frontier#2852_alt#2913_stored#2964 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2852_alt#2913_size#2965 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_use_dense#2957 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2852_to_sparse#2966 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_to_sparse#2966, ##frontier#2852_use_dense#2957, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_1272f5e6eebc497fbf7983d6053178f3

# block kernel 58
# arguments: ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_use_dense#2957 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2957, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_668b8da0294c448487f8e89683e14633

# block kernel 59
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_use_dense#2957 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2957, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_d0f7ef629f0644c58bfef358f4d19c4a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_d0f7ef629f0644c58bfef358f4d19c4a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_d0f7ef629f0644c58bfef358f4d19c4a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, glam_s_v20, v21, v22, v24)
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
# arguments: ##frontier#2852_use_dense#2957 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_9d8acf3f25be4005907c0100096d89ef

# block kernel 61
# arguments: ##G_T#2855_size#2969 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#2970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#2971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2973 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#2852_alt#2913_size#2968 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_est#2974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_use_dense#2967 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2967, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_8ad37f3ff5244d918be6726a306abcb5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min((max(min(v0[],v1[]),1) * max(min(min(v2[],v3[]),(v4[] / max(max(v2[],v3[]),1))),1)),v5[])
        v27[] := (v26[] > (0.04 * v5[]))
        return v6,v7,v8,v3,v9,v10,v27,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_8ad37f3ff5244d918be6726a306abcb5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_8ad37f3ff5244d918be6726a306abcb5_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, glam_s_v24, v25, glam_s_v26, glam_s_v27)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2852_alt#2913_nnz_count#2916 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#6563 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited, ###frontier#2852_alt#2913_nnz_count#2916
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
    Finch.@finch_kernel function kernel_ca09542af86247af89cf2f13f460693d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_ca09542af86247af89cf2f13f460693d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_ca09542af86247af89cf2f13f460693d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24)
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
# arguments: ###frontier#2852_alt#2913_stored#2975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2852_alt#2913_size#2976 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_use_dense#2967 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2852_to_sparse#2977 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_to_sparse#2977, ##frontier#2852_use_dense#2967, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_1272f5e6eebc497fbf7983d6053178f3

# block kernel 64
# arguments: ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_use_dense#2967 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2967, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_668b8da0294c448487f8e89683e14633

# block kernel 65
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_use_dense#2967 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#6623 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2967, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_2caa33181dcd4adfa86b991d94997975_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_2caa33181dcd4adfa86b991d94997975(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_2caa33181dcd4adfa86b991d94997975_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23, v24)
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
# arguments: ##frontier#2852_use_dense#2967 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_9d8acf3f25be4005907c0100096d89ef

# block kernel 67
# arguments: #frontier_stored#2856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2857 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_size#2860 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2862 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2863 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2865 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #push_pull_condition#2865, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_58abe113fd984057908479579e1bd58b

# block kernel 68
# arguments: #frontier_stored#2980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2981 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#2877_stored#2983 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2852_alt#2913_size#2979 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_est#2984 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_use_dense#2978 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2978, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_1bb5b9939d5c4d978775ba0382c3fd7f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v26,v11,v12,v13,v14,v15,v2,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

function kernel_1bb5b9939d5c4d978775ba0382c3fd7f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_results = kernel_1bb5b9939d5c4d978775ba0382c3fd7f_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2852_alt#2913_nnz_count#2916 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited, ###frontier#2852_alt#2913_nnz_count#2916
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
    Finch.@finch_kernel function kernel_1619f7022c9c444cbdc9423345624fd1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_1619f7022c9c444cbdc9423345624fd1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_1619f7022c9c444cbdc9423345624fd1_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v24)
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
# arguments: ###frontier#2852_alt#2913_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2852_alt#2913_size#2986 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_use_dense#2978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2852_to_sparse#2987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_to_sparse#2987, ##frontier#2852_use_dense#2978, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_1272f5e6eebc497fbf7983d6053178f3

# block kernel 71
# arguments: ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_use_dense#2978 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2978, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_668b8da0294c448487f8e89683e14633

# block kernel 72
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_use_dense#2978 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2978, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_672be6b8598349f3bd8503eaae74c363_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_672be6b8598349f3bd8503eaae74c363(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_672be6b8598349f3bd8503eaae74c363_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, glam_s_v19, v20, v21, v22, v24)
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
# arguments: ##frontier#2852_use_dense#2978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_9d8acf3f25be4005907c0100096d89ef

# block kernel 74
# arguments: ##G_T#2855_size#2990 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#2877_stored#2991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#2992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2994 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#2852_alt#2913_size#2989 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_est#2995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_use_dense#2988 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2988, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_021f026475904c798cee8723ebcc8f00_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min((max(min(v0[],v1[]),1) * max(min(min(v2[],v3[]),(v4[] / max(max(v2[],v3[]),1))),1)),v5[])
        v27[] := (v26[] > (0.04 * v5[]))
        return v6,v7,v8,v9,v3,v10,v27,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_021f026475904c798cee8723ebcc8f00(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_021f026475904c798cee8723ebcc8f00_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, glam_s_v24, v25, glam_s_v26, glam_s_v27)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2852_alt#2913_nnz_count#2916 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#7347 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited, ###frontier#2852_alt#2913_nnz_count#2916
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
    Finch.@finch_kernel function kernel_344389ec9c7641efa2bc183c371878fd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_344389ec9c7641efa2bc183c371878fd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_344389ec9c7641efa2bc183c371878fd_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v23, v24)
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
# arguments: ###frontier#2852_alt#2913_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2852_alt#2913_size#2997 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_use_dense#2988 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2852_to_sparse#2998 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_to_sparse#2998, ##frontier#2852_use_dense#2988, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_1272f5e6eebc497fbf7983d6053178f3

# block kernel 77
# arguments: ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_use_dense#2988 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2988, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_668b8da0294c448487f8e89683e14633

# block kernel 78
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_use_dense#2988 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#7407 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_use_dense#2988, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_5d237c8f3d74413ba3257828ac90e811_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_5d237c8f3d74413ba3257828ac90e811(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_5d237c8f3d74413ba3257828ac90e811_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, v21, v22, v23, v24)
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
# arguments: ##frontier#2852_use_dense#2988 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_9d8acf3f25be4005907c0100096d89ef

# block kernel 80
# arguments: ##frontier#2852_stored#2872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2866_size#2871 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#2873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#2870 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #frontier_use_dense#2870, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_842e56e7d2d94f21a1051f911691420b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := min(max(v0[],1),v1[])
        v25[] := (v24[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v25,v17,v18,v19,v20,v21,v22,v23
    end
end)

function kernel_842e56e7d2d94f21a1051f911691420b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25)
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
    glam_results = kernel_842e56e7d2d94f21a1051f911691420b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24, glam_s_v25)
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
# arguments: ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#2866_nnz_count#2869 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited, ##frontier_alt#2866_nnz_count#2869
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
    Finch.@finch_kernel function kernel_4f656315c3dd432693683861cbc4b93c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

function kernel_4f656315c3dd432693683861cbc4b93c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_4f656315c3dd432693683861cbc4b93c_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, glam_s_v22, v23)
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
# arguments: ##frontier_alt#2866_stored#2874 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2866_size#2875 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2870 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#2876 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #frontier_to_sparse#2876, #frontier_use_dense#2870, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_15743789040345e9a09f3f593903e2fd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := (v0[] > (0.04 * v1[]))
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= !(v24[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v25,v24,v17,v18,v19,v20,v21,v22,v23
    end
end)

function kernel_15743789040345e9a09f3f593903e2fd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25)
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
    glam_results = kernel_15743789040345e9a09f3f593903e2fd_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24, glam_s_v25)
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
# arguments: ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2870 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #frontier_use_dense#2870, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_55ccdfa0615642a09f1f65300b179844_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

function kernel_55ccdfa0615642a09f1f65300b179844(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_55ccdfa0615642a09f1f65300b179844_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23)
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
# arguments: ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2870 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #frontier_use_dense#2870, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_55ccdfa0615642a09f1f65300b179844

# block kernel 85
# arguments: ##frontier#2852_stored#2872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2866_size#2871 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#2873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#2870 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #frontier_use_dense#2870, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_842e56e7d2d94f21a1051f911691420b

# block kernel 86
# arguments: #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#2866_nnz_count#2869 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited, ##frontier_alt#2866_nnz_count#2869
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
    Finch.@finch_kernel function kernel_a2a05cb866094fb5ae6a05c8728e3d56_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

function kernel_a2a05cb866094fb5ae6a05c8728e3d56(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_a2a05cb866094fb5ae6a05c8728e3d56_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, glam_s_v22, v23)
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
# arguments: ##frontier_alt#2866_stored#2874 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2866_size#2875 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2870 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#2876 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #frontier_to_sparse#2876, #frontier_use_dense#2870, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
# reuses kernel_15743789040345e9a09f3f593903e2fd

# block kernel 88
# arguments: #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2870 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #frontier_use_dense#2870, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_81609e989523410bb52e369d286f2907_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

function kernel_81609e989523410bb52e369d286f2907(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_81609e989523410bb52e369d286f2907_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23)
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
# arguments: #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2870 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #frontier_use_dense#2870, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_8811c8a8f1f8434c8ab446d2d848c531_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

function kernel_8811c8a8f1f8434c8ab446d2d848c531(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_8811c8a8f1f8434c8ab446d2d848c531_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23)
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
# arguments: #frontier_use_dense#2870 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2868 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #frontier_in_dense#2868, #frontier_use_dense#2870, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_bf171467666e4af2a234af6323c881f0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v23,v0,v17,v18,v19,v20,v21,v1,v22
    end
end)

function kernel_bf171467666e4af2a234af6323c881f0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_bf171467666e4af2a234af6323c881f0_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, v21, v22, glam_s_v23)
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
# arguments: ##frontier_alt#2866_stored#2999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2868 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #frontier_in_dense#2868, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_b5526caa205740f0a9a3ba32031003a4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= (v0[] > 0.0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24,v23
    end
end)

function kernel_b5526caa205740f0a9a3ba32031003a4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_b5526caa205740f0a9a3ba32031003a4_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24)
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
# arguments: #frontier_stored#3000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2855_stored#2993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2852_alt#2913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2855 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2866 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2868 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2877 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2855_stored#2861, ##G_T#2855_stored#2932, ##G_T#2855_stored#2952, ##G_T#2855_stored#2972, ##G_T#2855_stored#2993, ##frontier#2852_alt#2913, ##frontier#2852_in_dense#2915, #G_T#2855, #G_stored#2858, #G_stored#2921, #G_stored#2941, #G_stored#2961, #G_stored#2982, #frontier#2852, #frontier_alt#2866, #frontier_in_dense#2868, #unvisited_alt#2877, #unvisited_in_dense#2879, G, frontier, level, level_idx, nonempty, unvisited
# reuses kernel_b5526caa205740f0a9a3ba32031003a4

# block kernel 93
# arguments: #unvisited_in_dense#2879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2852_in_dense#2915 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_alt#2912 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#2852_in_dense#2915, #unvisited_in_alt#2912, level
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_e8e3e580da774aa28b0b548bc7df2eae_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_e8e3e580da774aa28b0b548bc7df2eae(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_e8e3e580da774aa28b0b548bc7df2eae_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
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
    local nG0, frontier, level, unvisited, _unvisited_nnz_count_2880, level_idx, nonempty, _init_arg_2853, _frontier_2852, _G_T_2855, _G_stored_2858, __G_T_2855_stored_2861, _init_arg_2867, _frontier_alt_2866, __frontier_alt_2866_nnz_count_2869, _frontier_in_dense_2868, _init_arg_2878, _unvisited_alt_2877, _unvisited_in_dense_2879, _init_arg_2914, __frontier_2852_alt_2913, ___frontier_2852_alt_2913_nnz_count_2916, __frontier_2852_in_dense_2915, _G_stored_2921, __G_T_2855_stored_2932, _G_stored_2941, __G_T_2855_stored_2952, _G_stored_2961, __G_T_2855_stored_2972, _G_stored_2982, __G_T_2855_stored_2993, __frontier_alt_2866_size_2883, _unvisited_size_2882, _unvisited_stored_2884, _unvisited_est_2885, _unvisited_use_dense_2881, _unvisited_nnz_delta_3253, _unvisited_stored_2886, _unvisited_size_2887, _unvisited_to_sparse_2888, _unvisited_size_2889, __unvisited_alt_2877_stored_2890, _unvisited_est_2891, _unvisited_stored_2892, _unvisited_size_2893, _unvisited_to_sparse_2894, _frontier_stored_2856, _G_size_2857, _unvisited_stored_2859, __G_T_2855_size_2860, _frontier_size_2862, _push_pull_cost_2863, _push_pull_cost_2864, _push_pull_condition_2865, ___frontier_2852_alt_2913_size_2918, __frontier_alt_2866_size_2919, _G_size_2920, _unvisited_stored_2922, __frontier_2852_est_2923, __frontier_2852_use_dense_2917, ___frontier_2852_alt_2913_stored_2924, ___frontier_2852_alt_2913_size_2925, __frontier_2852_to_sparse_2926, ___frontier_2852_alt_2913_size_2928, __G_T_2855_size_2929, _unvisited_stored_2930, __frontier_alt_2866_size_2931, __frontier_2852_est_2933, __frontier_2852_use_dense_2927, _short_circuit_4252, ___frontier_2852_alt_2913_stored_2934, ___frontier_2852_alt_2913_size_2935, __frontier_2852_to_sparse_2936, _short_circuit_4312, ___frontier_2852_alt_2913_size_2938, __frontier_alt_2866_size_2939, _G_size_2940, __unvisited_alt_2877_stored_2942, __frontier_2852_est_2943, __frontier_2852_use_dense_2937, ___frontier_2852_alt_2913_stored_2944, ___frontier_2852_alt_2913_size_2945, __frontier_2852_to_sparse_2946, ___frontier_2852_alt_2913_size_2948, __G_T_2855_size_2949, __unvisited_alt_2877_stored_2950, __frontier_alt_2866_size_2951, __frontier_2852_est_2953, __frontier_2852_use_dense_2947, _short_circuit_5034, ___frontier_2852_alt_2913_stored_2954, ___frontier_2852_alt_2913_size_2955, __frontier_2852_to_sparse_2956, _short_circuit_5094, _frontier_size_2897, _frontier_stored_2898, _unvisited_size_2896, _frontier_negated_2899, _unvisited_stored_2900, _unvisited_est_2901, _unvisited_use_dense_2895, _unvisited_nnz_delta_5503, _unvisited_stored_2902, _unvisited_size_2903, _unvisited_to_sparse_2904, _unvisited_size_2905, _frontier_negated_2906, __unvisited_alt_2877_stored_2907, _unvisited_est_2908, _unvisited_stored_2909, _unvisited_size_2910, _unvisited_to_sparse_2911, ___frontier_2852_alt_2913_size_2958, _frontier_stored_2959, _G_size_2960, _unvisited_stored_2962, __frontier_2852_est_2963, __frontier_2852_use_dense_2957, ___frontier_2852_alt_2913_stored_2964, ___frontier_2852_alt_2913_size_2965, __frontier_2852_to_sparse_2966, ___frontier_2852_alt_2913_size_2968, __G_T_2855_size_2969, _unvisited_stored_2970, _frontier_stored_2971, _frontier_size_2973, __frontier_2852_est_2974, __frontier_2852_use_dense_2967, _short_circuit_6563, ___frontier_2852_alt_2913_stored_2975, ___frontier_2852_alt_2913_size_2976, __frontier_2852_to_sparse_2977, _short_circuit_6623, ___frontier_2852_alt_2913_size_2979, _frontier_stored_2980, _G_size_2981, __unvisited_alt_2877_stored_2983, __frontier_2852_est_2984, __frontier_2852_use_dense_2978, ___frontier_2852_alt_2913_stored_2985, ___frontier_2852_alt_2913_size_2986, __frontier_2852_to_sparse_2987, ___frontier_2852_alt_2913_size_2989, __G_T_2855_size_2990, __unvisited_alt_2877_stored_2991, _frontier_stored_2992, _frontier_size_2994, __frontier_2852_est_2995, __frontier_2852_use_dense_2988, _short_circuit_7347, ___frontier_2852_alt_2913_stored_2996, ___frontier_2852_alt_2913_size_2997, __frontier_2852_to_sparse_2998, _short_circuit_7407, __frontier_alt_2866_size_2871, __frontier_2852_stored_2872, _frontier_est_2873, _frontier_use_dense_2870, __frontier_alt_2866_stored_2874, __frontier_alt_2866_size_2875, _frontier_to_sparse_2876, __frontier_alt_2866_stored_2999, _frontier_stored_3000, _unvisited_in_alt_2912
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(nG0[])), Finch.PlusOneVector(Int64[])))
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(nG0[]))), Int(nG0[])))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _unvisited_nnz_count_2880 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_2880 = glam_release!(_unvisited_nnz_count_2880, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _unvisited_nnz_count_2880 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_2880, ) = kernel_adede48bcf564e55879d87ab7dfb5664(frontier, source, unvisited, G, level, level_idx, nonempty, _unvisited_nnz_count_2880, finch_size(unvisited, 0))
    _init_arg_2853 = glam_size(frontier, 0)
    _frontier_2852 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2853[]))), Int(_init_arg_2853[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2853[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2853 = glam_release!(_init_arg_2853, glam_args)
    _G_T_2855 = glam_transpose(G, (1, 0,))
    _G_stored_2858 = glam_dimension_size(G, 1)
    __G_T_2855_stored_2861 = glam_dimension_size(_G_T_2855, 1)
    _init_arg_2867 = glam_size(frontier, 0)
    _frontier_alt_2866 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2867[]))), Int(_init_arg_2867[])))
    _init_arg_2867 = glam_release!(_init_arg_2867, glam_args)
    __frontier_alt_2866_nnz_count_2869 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_2868 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_2855_stored_2861, _G_T_2855, _G_stored_2858, _frontier_2852, _frontier_alt_2866, _frontier_in_dense_2868, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_5a3c9768d4364c1c8a6e6ab684e83661(__G_T_2855_stored_2861, _G_T_2855, _G_stored_2858, _frontier_2852, _frontier_alt_2866, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_2868)
    _init_arg_2878 = glam_size(unvisited, 0)
    _unvisited_alt_2877 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2878[]))), Int(_init_arg_2878[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2878[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2878 = glam_release!(_init_arg_2878, glam_args)
    _unvisited_in_dense_2879 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_2855_stored_2861, _G_T_2855, _G_stored_2858, _frontier_2852, _frontier_alt_2866, _frontier_in_dense_2868, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_e701fcff486349a6906900216ecb5567(__G_T_2855_stored_2861, _G_T_2855, _G_stored_2858, _frontier_2852, _frontier_alt_2866, _frontier_in_dense_2868, _unvisited_alt_2877, G, frontier, level, level_idx, nonempty, unvisited, _unvisited_in_dense_2879)
    _init_arg_2914 = glam_size(_frontier_2852, 0)
    __frontier_2852_alt_2913 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2914[]))), Int(_init_arg_2914[])))
    _init_arg_2914 = glam_release!(_init_arg_2914, glam_args)
    ___frontier_2852_alt_2913_nnz_count_2916 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_2852_in_dense_2915 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_2855_stored_2861, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _frontier_2852, _frontier_alt_2866, _frontier_in_dense_2868, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_f536ddf7d8c74564a17669fe9f321b40(__G_T_2855_stored_2861, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _frontier_2852, _frontier_alt_2866, _frontier_in_dense_2868, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, nonempty, unvisited, __frontier_2852_in_dense_2915)
    _G_stored_2921 = glam_dimension_size(G, 1)
    __G_T_2855_stored_2932 = glam_dimension_size(_G_T_2855, 1)
    _G_stored_2941 = glam_dimension_size(G, 1)
    __G_T_2855_stored_2952 = glam_dimension_size(_G_T_2855, 1)
    _G_stored_2961 = glam_dimension_size(G, 1)
    __G_T_2855_stored_2972 = glam_dimension_size(_G_T_2855, 1)
    _G_stored_2982 = glam_dimension_size(G, 1)
    __G_T_2855_stored_2993 = glam_dimension_size(_G_T_2855, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_2852_in_dense_2915 = glam_release!(__frontier_2852_in_dense_2915, glam_args)
        if _frontier_in_dense_2868[]
            _frontier_in_dense_2868 = glam_release!(_frontier_in_dense_2868, glam_args)
            __frontier_alt_2866_size_2883 = glam_size(_frontier_alt_2866, 0)
            if _unvisited_in_dense_2879[]
                _unvisited_in_dense_2879 = glam_release!(_unvisited_in_dense_2879, glam_args)
                _unvisited_size_2882 = glam_size(unvisited, 0)
                _unvisited_stored_2884 = glam_nnz(unvisited, _unvisited_nnz_count_2880, 0)
                _unvisited_est_2885 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2881 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_use_dense_2881, G, frontier, level, level_idx, unvisited, ) = kernel_ac7b5e4dbf44475d82d00e5b25dcd9fc(_unvisited_stored_2884, __frontier_alt_2866_size_2883, _unvisited_size_2882, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, G, frontier, level, level_idx, unvisited, _unvisited_est_2885, _unvisited_use_dense_2881)
                __frontier_alt_2866_size_2883 = glam_release!(__frontier_alt_2866_size_2883, glam_args)
                _unvisited_est_2885 = glam_release!(_unvisited_est_2885, glam_args)
                _unvisited_size_2882 = glam_release!(_unvisited_size_2882, glam_args)
                _unvisited_stored_2884 = glam_release!(_unvisited_stored_2884, glam_args)
                if _unvisited_use_dense_2881[]
                    _unvisited_nnz_delta_3253 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2880, ) = kernel_9a3d1713f7934869bcb7663a56e9e8c9(level, _frontier_alt_2866, level_idx, unvisited, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _unvisited_alt_2877, G, frontier, _unvisited_nnz_count_2880, _unvisited_nnz_delta_3253, finch_size(level, 0))
                    _unvisited_nnz_delta_3253 = glam_release!(_unvisited_nnz_delta_3253, glam_args)
                    _unvisited_use_dense_2881 = glam_release!(_unvisited_use_dense_2881, glam_args)
                    _unvisited_stored_2886 = glam_nnz(unvisited, _unvisited_nnz_count_2880, 0)
                    _unvisited_size_2887 = glam_size(unvisited, 0)
                    _unvisited_use_dense_2881 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2888 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_to_sparse_2888, _unvisited_use_dense_2881, G, frontier, level, level_idx, unvisited, ) = kernel_66725447cc584ff7881f9a67c7b15f82(_unvisited_stored_2886, _unvisited_size_2887, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_2881, _unvisited_to_sparse_2888)
                    _unvisited_size_2887 = glam_release!(_unvisited_size_2887, glam_args)
                    _unvisited_stored_2886 = glam_release!(_unvisited_stored_2886, glam_args)
                    if _unvisited_to_sparse_2888[]
                        _unvisited_to_sparse_2888 = glam_release!(_unvisited_to_sparse_2888, glam_args)
                        _unvisited_alt_2877 = glam_release!(_unvisited_alt_2877, glam_args)
                        _unvisited_alt_2877 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_use_dense_2881, G, frontier, level, level_idx, unvisited, ) = kernel_476de76bc049456c833aac0f8f88afac(unvisited, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_use_dense_2881, G, frontier, level, level_idx, _unvisited_alt_2877, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2888 = glam_release!(_unvisited_to_sparse_2888, glam_args)
                    end
                else
                    _unvisited_alt_2877 = glam_release!(_unvisited_alt_2877, glam_args)
                    _unvisited_alt_2877 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_use_dense_2881, G, frontier, level, level_idx, unvisited, ) = kernel_0f6a3649584f4f4496274cab74035813(level, _frontier_alt_2866, level_idx, unvisited, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _unvisited_use_dense_2881, G, frontier, _unvisited_alt_2877, finch_size(level, 0))
                end
            else
                _unvisited_in_dense_2879 = glam_release!(_unvisited_in_dense_2879, glam_args)
                _unvisited_size_2889 = glam_size(unvisited, 0)
                __unvisited_alt_2877_stored_2890 = glam_dimension_size(_unvisited_alt_2877, 0)
                _unvisited_est_2891 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2881 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_use_dense_2881, G, frontier, level, level_idx, unvisited, ) = kernel_ac7b5e4dbf44475d82d00e5b25dcd9fc(__unvisited_alt_2877_stored_2890, __frontier_alt_2866_size_2883, _unvisited_size_2889, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, G, frontier, level, level_idx, unvisited, _unvisited_est_2891, _unvisited_use_dense_2881)
                __frontier_alt_2866_size_2883 = glam_release!(__frontier_alt_2866_size_2883, glam_args)
                __unvisited_alt_2877_stored_2890 = glam_release!(__unvisited_alt_2877_stored_2890, glam_args)
                _unvisited_est_2891 = glam_release!(_unvisited_est_2891, glam_args)
                _unvisited_size_2889 = glam_release!(_unvisited_size_2889, glam_args)
                if _unvisited_use_dense_2881[]
                    _unvisited_nnz_count_2880 = glam_release!(_unvisited_nnz_count_2880, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(level, 0), ))
                    _unvisited_nnz_count_2880 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2880, ) = kernel_ef7c236455074729b2683ce7548ae724(level, _frontier_alt_2866, level_idx, _unvisited_alt_2877, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, G, frontier, unvisited, _unvisited_nnz_count_2880, finch_size(level, 0))
                    _unvisited_use_dense_2881 = glam_release!(_unvisited_use_dense_2881, glam_args)
                    _unvisited_stored_2892 = glam_nnz(unvisited, _unvisited_nnz_count_2880, 0)
                    _unvisited_size_2893 = glam_size(unvisited, 0)
                    _unvisited_use_dense_2881 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2894 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_to_sparse_2894, _unvisited_use_dense_2881, G, frontier, level, level_idx, unvisited, ) = kernel_66725447cc584ff7881f9a67c7b15f82(_unvisited_stored_2892, _unvisited_size_2893, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_2881, _unvisited_to_sparse_2894)
                    _unvisited_size_2893 = glam_release!(_unvisited_size_2893, glam_args)
                    _unvisited_stored_2892 = glam_release!(_unvisited_stored_2892, glam_args)
                    if _unvisited_to_sparse_2894[]
                        _unvisited_to_sparse_2894 = glam_release!(_unvisited_to_sparse_2894, glam_args)
                        _unvisited_alt_2877 = glam_release!(_unvisited_alt_2877, glam_args)
                        _unvisited_alt_2877 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_use_dense_2881, G, frontier, level, level_idx, unvisited, ) = kernel_476de76bc049456c833aac0f8f88afac(unvisited, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_use_dense_2881, G, frontier, level, level_idx, _unvisited_alt_2877, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2894 = glam_release!(_unvisited_to_sparse_2894, glam_args)
                    end
                else
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_use_dense_2881, G, frontier, level, level_idx, unvisited, ) = kernel_b64939a470284793a033533cd556d3be(level, _frontier_alt_2866, level_idx, _unvisited_alt_2877, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _unvisited_use_dense_2881, G, frontier, unvisited, finch_size(level, 0))
                end
            end
            _unvisited_in_dense_2879 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, _unvisited_use_dense_2881, G, frontier, level, level_idx, unvisited, ) = kernel_931cc7b3baec49c9a005e405b9beb924(_unvisited_use_dense_2881, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_2879)
            _frontier_stored_2856 = glam_nnz(_frontier_alt_2866, __frontier_alt_2866_nnz_count_2869, 0)
            _G_size_2857 = glam_size(G, 0)
            if _unvisited_use_dense_2881[]
                _unvisited_use_dense_2881 = glam_release!(_unvisited_use_dense_2881, glam_args)
                _unvisited_stored_2859 = glam_nnz(unvisited, _unvisited_nnz_count_2880, 0)
                __G_T_2855_size_2860 = glam_size(_G_T_2855, 0)
                _frontier_size_2862 = glam_size(_frontier_alt_2866, 0)
                _push_pull_cost_2863 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2864 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2865 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _push_pull_condition_2865, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_58abe113fd984057908479579e1bd58b(_frontier_stored_2856, _G_size_2857, _G_stored_2858, _unvisited_stored_2859, __G_T_2855_size_2860, __G_T_2855_stored_2861, _frontier_size_2862, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _push_pull_cost_2863, _push_pull_cost_2864, _push_pull_condition_2865)
                __G_T_2855_size_2860 = glam_release!(__G_T_2855_size_2860, glam_args)
                _G_size_2857 = glam_release!(_G_size_2857, glam_args)
                _frontier_size_2862 = glam_release!(_frontier_size_2862, glam_args)
                _frontier_stored_2856 = glam_release!(_frontier_stored_2856, glam_args)
                _push_pull_cost_2863 = glam_release!(_push_pull_cost_2863, glam_args)
                _push_pull_cost_2864 = glam_release!(_push_pull_cost_2864, glam_args)
                _unvisited_stored_2859 = glam_release!(_unvisited_stored_2859, glam_args)
                if _push_pull_condition_2865[]
                    _push_pull_condition_2865 = glam_release!(_push_pull_condition_2865, glam_args)
                    ___frontier_2852_alt_2913_size_2918 = glam_size(__frontier_2852_alt_2913, 0)
                    __frontier_alt_2866_size_2919 = glam_size(_frontier_alt_2866, 0)
                    _G_size_2920 = glam_size(G, 0)
                    _unvisited_stored_2922 = glam_nnz(unvisited, _unvisited_nnz_count_2880, 0)
                    __frontier_2852_est_2923 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2852_use_dense_2917 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2917, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_a1335ef2025546d19bde71871f100644(__frontier_alt_2866_size_2919, _G_size_2920, _G_stored_2921, _unvisited_stored_2922, ___frontier_2852_alt_2913_size_2918, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_est_2923, __frontier_2852_use_dense_2917)
                    ___frontier_2852_alt_2913_size_2918 = glam_release!(___frontier_2852_alt_2913_size_2918, glam_args)
                    __frontier_2852_est_2923 = glam_release!(__frontier_2852_est_2923, glam_args)
                    __frontier_alt_2866_size_2919 = glam_release!(__frontier_alt_2866_size_2919, glam_args)
                    _G_size_2920 = glam_release!(_G_size_2920, glam_args)
                    _unvisited_stored_2922 = glam_release!(_unvisited_stored_2922, glam_args)
                    if __frontier_2852_use_dense_2917[]
                        ___frontier_2852_alt_2913_nnz_count_2916 = glam_release!(___frontier_2852_alt_2913_nnz_count_2916, glam_args)
                        __frontier_2852_alt_2913 = glam_release!(__frontier_2852_alt_2913, glam_args)
                        __frontier_2852_alt_2913 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2852_alt_2913_nnz_count_2916 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ___frontier_2852_alt_2913_nnz_count_2916, ) = kernel_38fa9fa7964c409e82e9ea6bd319b4a8(_frontier_alt_2866, G, unvisited, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _unvisited_alt_2877, _unvisited_in_dense_2879, frontier, level, level_idx, __frontier_2852_alt_2913, ___frontier_2852_alt_2913_nnz_count_2916, finch_size(_frontier_alt_2866, 0), finch_size(G, 1))
                        __frontier_2852_use_dense_2917 = glam_release!(__frontier_2852_use_dense_2917, glam_args)
                        ___frontier_2852_alt_2913_stored_2924 = glam_nnz(__frontier_2852_alt_2913, ___frontier_2852_alt_2913_nnz_count_2916, 0)
                        ___frontier_2852_alt_2913_size_2925 = glam_size(__frontier_2852_alt_2913, 0)
                        __frontier_2852_use_dense_2917 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2852_to_sparse_2926 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_to_sparse_2926, __frontier_2852_use_dense_2917, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_1272f5e6eebc497fbf7983d6053178f3(___frontier_2852_alt_2913_stored_2924, ___frontier_2852_alt_2913_size_2925, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_use_dense_2917, __frontier_2852_to_sparse_2926)
                        ___frontier_2852_alt_2913_size_2925 = glam_release!(___frontier_2852_alt_2913_size_2925, glam_args)
                        ___frontier_2852_alt_2913_stored_2924 = glam_release!(___frontier_2852_alt_2913_stored_2924, glam_args)
                        if __frontier_2852_to_sparse_2926[]
                            __frontier_2852_to_sparse_2926 = glam_release!(__frontier_2852_to_sparse_2926, glam_args)
                            _frontier_2852 = glam_release!(_frontier_2852, glam_args)
                            _frontier_2852 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2852_alt_2913, 0), ))
                            (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2917, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_668b8da0294c448487f8e89683e14633(__frontier_2852_alt_2913, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_use_dense_2917, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _frontier_2852, finch_size(__frontier_2852_alt_2913, 0))
                        else
                            __frontier_2852_to_sparse_2926 = glam_release!(__frontier_2852_to_sparse_2926, glam_args)
                        end
                    else
                        _frontier_2852 = glam_release!(_frontier_2852, glam_args)
                        _frontier_2852 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2917, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_f5189d8685b24ad2930763dfec316142(_frontier_alt_2866, G, unvisited, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2917, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _unvisited_alt_2877, _unvisited_in_dense_2879, frontier, level, level_idx, _frontier_2852, finch_size(_frontier_alt_2866, 0), finch_size(G, 1))
                    end
                    __frontier_2852_in_dense_2915 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_9d8acf3f25be4005907c0100096d89ef(__frontier_2852_use_dense_2917, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_in_dense_2915)
                    __frontier_2852_use_dense_2917 = glam_release!(__frontier_2852_use_dense_2917, glam_args)
                else
                    _push_pull_condition_2865 = glam_release!(_push_pull_condition_2865, glam_args)
                    ___frontier_2852_alt_2913_size_2928 = glam_size(__frontier_2852_alt_2913, 0)
                    __G_T_2855_size_2929 = glam_size(_G_T_2855, 0)
                    _unvisited_stored_2930 = glam_nnz(unvisited, _unvisited_nnz_count_2880, 0)
                    __frontier_alt_2866_size_2931 = glam_size(_frontier_alt_2866, 0)
                    __frontier_2852_est_2933 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2852_use_dense_2927 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2927, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_d1aece079667494cbdc12c346f49e72e(__G_T_2855_size_2929, _unvisited_stored_2930, __frontier_alt_2866_size_2931, __G_T_2855_stored_2932, ___frontier_2852_alt_2913_size_2928, __G_T_2855_stored_2861, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_est_2933, __frontier_2852_use_dense_2927)
                    ___frontier_2852_alt_2913_size_2928 = glam_release!(___frontier_2852_alt_2913_size_2928, glam_args)
                    __G_T_2855_size_2929 = glam_release!(__G_T_2855_size_2929, glam_args)
                    __frontier_2852_est_2933 = glam_release!(__frontier_2852_est_2933, glam_args)
                    __frontier_alt_2866_size_2931 = glam_release!(__frontier_alt_2866_size_2931, glam_args)
                    _unvisited_stored_2930 = glam_release!(_unvisited_stored_2930, glam_args)
                    if __frontier_2852_use_dense_2927[]
                        ___frontier_2852_alt_2913_nnz_count_2916 = glam_release!(___frontier_2852_alt_2913_nnz_count_2916, glam_args)
                        __frontier_2852_alt_2913 = glam_release!(__frontier_2852_alt_2913, glam_args)
                        __frontier_2852_alt_2913 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2855, 0), ))
                        ___frontier_2852_alt_2913_nnz_count_2916 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_4252 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ___frontier_2852_alt_2913_nnz_count_2916, ) = kernel_c4369a30f90e4cb38ea9b60dc1e7b29d(_frontier_alt_2866, _G_T_2855, unvisited, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, __frontier_2852_alt_2913, ___frontier_2852_alt_2913_nnz_count_2916, _short_circuit_4252, finch_size(_frontier_alt_2866, 0), finch_size(_G_T_2855, 0))
                        __frontier_2852_use_dense_2927 = glam_release!(__frontier_2852_use_dense_2927, glam_args)
                        _short_circuit_4252 = glam_release!(_short_circuit_4252, glam_args)
                        ___frontier_2852_alt_2913_stored_2934 = glam_nnz(__frontier_2852_alt_2913, ___frontier_2852_alt_2913_nnz_count_2916, 0)
                        ___frontier_2852_alt_2913_size_2935 = glam_size(__frontier_2852_alt_2913, 0)
                        __frontier_2852_use_dense_2927 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2852_to_sparse_2936 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_to_sparse_2936, __frontier_2852_use_dense_2927, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_1272f5e6eebc497fbf7983d6053178f3(___frontier_2852_alt_2913_stored_2934, ___frontier_2852_alt_2913_size_2935, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_use_dense_2927, __frontier_2852_to_sparse_2936)
                        ___frontier_2852_alt_2913_size_2935 = glam_release!(___frontier_2852_alt_2913_size_2935, glam_args)
                        ___frontier_2852_alt_2913_stored_2934 = glam_release!(___frontier_2852_alt_2913_stored_2934, glam_args)
                        if __frontier_2852_to_sparse_2936[]
                            __frontier_2852_to_sparse_2936 = glam_release!(__frontier_2852_to_sparse_2936, glam_args)
                            _frontier_2852 = glam_release!(_frontier_2852, glam_args)
                            _frontier_2852 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2852_alt_2913, 0), ))
                            (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2927, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_668b8da0294c448487f8e89683e14633(__frontier_2852_alt_2913, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_use_dense_2927, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _frontier_2852, finch_size(__frontier_2852_alt_2913, 0))
                        else
                            __frontier_2852_to_sparse_2936 = glam_release!(__frontier_2852_to_sparse_2936, glam_args)
                        end
                    else
                        _frontier_2852 = glam_release!(_frontier_2852, glam_args)
                        _frontier_2852 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2855, 0), ))
                        _short_circuit_4312 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2927, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_04e221ff9aa54eeabb2ad73d49564e4c(_frontier_alt_2866, _G_T_2855, unvisited, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2927, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, _frontier_2852, _short_circuit_4312, finch_size(_frontier_alt_2866, 0), finch_size(_G_T_2855, 0))
                        _short_circuit_4312 = glam_release!(_short_circuit_4312, glam_args)
                    end
                    __frontier_2852_in_dense_2915 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_9d8acf3f25be4005907c0100096d89ef(__frontier_2852_use_dense_2927, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_in_dense_2915)
                    __frontier_2852_use_dense_2927 = glam_release!(__frontier_2852_use_dense_2927, glam_args)
                end
            else
                _unvisited_use_dense_2881 = glam_release!(_unvisited_use_dense_2881, glam_args)
                _unvisited_stored_2859 = glam_dimension_size(_unvisited_alt_2877, 0)
                __G_T_2855_size_2860 = glam_size(_G_T_2855, 0)
                _frontier_size_2862 = glam_size(_frontier_alt_2866, 0)
                _push_pull_cost_2863 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2864 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2865 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _push_pull_condition_2865, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_58abe113fd984057908479579e1bd58b(_frontier_stored_2856, _G_size_2857, _G_stored_2858, _unvisited_stored_2859, __G_T_2855_size_2860, __G_T_2855_stored_2861, _frontier_size_2862, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _push_pull_cost_2863, _push_pull_cost_2864, _push_pull_condition_2865)
                __G_T_2855_size_2860 = glam_release!(__G_T_2855_size_2860, glam_args)
                _G_size_2857 = glam_release!(_G_size_2857, glam_args)
                _frontier_size_2862 = glam_release!(_frontier_size_2862, glam_args)
                _frontier_stored_2856 = glam_release!(_frontier_stored_2856, glam_args)
                _push_pull_cost_2863 = glam_release!(_push_pull_cost_2863, glam_args)
                _push_pull_cost_2864 = glam_release!(_push_pull_cost_2864, glam_args)
                _unvisited_stored_2859 = glam_release!(_unvisited_stored_2859, glam_args)
                if _push_pull_condition_2865[]
                    _push_pull_condition_2865 = glam_release!(_push_pull_condition_2865, glam_args)
                    ___frontier_2852_alt_2913_size_2938 = glam_size(__frontier_2852_alt_2913, 0)
                    __frontier_alt_2866_size_2939 = glam_size(_frontier_alt_2866, 0)
                    _G_size_2940 = glam_size(G, 0)
                    __unvisited_alt_2877_stored_2942 = glam_dimension_size(_unvisited_alt_2877, 0)
                    __frontier_2852_est_2943 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2852_use_dense_2937 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2937, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_335f5a1886f046b292ad5fea01680db5(__frontier_alt_2866_size_2939, _G_size_2940, _G_stored_2941, __unvisited_alt_2877_stored_2942, ___frontier_2852_alt_2913_size_2938, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_est_2943, __frontier_2852_use_dense_2937)
                    ___frontier_2852_alt_2913_size_2938 = glam_release!(___frontier_2852_alt_2913_size_2938, glam_args)
                    __frontier_2852_est_2943 = glam_release!(__frontier_2852_est_2943, glam_args)
                    __frontier_alt_2866_size_2939 = glam_release!(__frontier_alt_2866_size_2939, glam_args)
                    __unvisited_alt_2877_stored_2942 = glam_release!(__unvisited_alt_2877_stored_2942, glam_args)
                    _G_size_2940 = glam_release!(_G_size_2940, glam_args)
                    if __frontier_2852_use_dense_2937[]
                        ___frontier_2852_alt_2913_nnz_count_2916 = glam_release!(___frontier_2852_alt_2913_nnz_count_2916, glam_args)
                        __frontier_2852_alt_2913 = glam_release!(__frontier_2852_alt_2913, glam_args)
                        __frontier_2852_alt_2913 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2852_alt_2913_nnz_count_2916 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ___frontier_2852_alt_2913_nnz_count_2916, ) = kernel_1ea80d53860c4118b82846329a4cc0fc(_frontier_alt_2866, G, _unvisited_alt_2877, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _unvisited_in_dense_2879, frontier, level, level_idx, unvisited, __frontier_2852_alt_2913, ___frontier_2852_alt_2913_nnz_count_2916, finch_size(_frontier_alt_2866, 0), finch_size(G, 1))
                        __frontier_2852_use_dense_2937 = glam_release!(__frontier_2852_use_dense_2937, glam_args)
                        ___frontier_2852_alt_2913_stored_2944 = glam_nnz(__frontier_2852_alt_2913, ___frontier_2852_alt_2913_nnz_count_2916, 0)
                        ___frontier_2852_alt_2913_size_2945 = glam_size(__frontier_2852_alt_2913, 0)
                        __frontier_2852_use_dense_2937 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2852_to_sparse_2946 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_to_sparse_2946, __frontier_2852_use_dense_2937, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_1272f5e6eebc497fbf7983d6053178f3(___frontier_2852_alt_2913_stored_2944, ___frontier_2852_alt_2913_size_2945, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_use_dense_2937, __frontier_2852_to_sparse_2946)
                        ___frontier_2852_alt_2913_size_2945 = glam_release!(___frontier_2852_alt_2913_size_2945, glam_args)
                        ___frontier_2852_alt_2913_stored_2944 = glam_release!(___frontier_2852_alt_2913_stored_2944, glam_args)
                        if __frontier_2852_to_sparse_2946[]
                            __frontier_2852_to_sparse_2946 = glam_release!(__frontier_2852_to_sparse_2946, glam_args)
                            _frontier_2852 = glam_release!(_frontier_2852, glam_args)
                            _frontier_2852 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2852_alt_2913, 0), ))
                            (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2937, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_668b8da0294c448487f8e89683e14633(__frontier_2852_alt_2913, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_use_dense_2937, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _frontier_2852, finch_size(__frontier_2852_alt_2913, 0))
                        else
                            __frontier_2852_to_sparse_2946 = glam_release!(__frontier_2852_to_sparse_2946, glam_args)
                        end
                    else
                        _frontier_2852 = glam_release!(_frontier_2852, glam_args)
                        _frontier_2852 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2937, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_c62f455c1c6442769fe480ec3cc0d4d4(_frontier_alt_2866, G, _unvisited_alt_2877, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2937, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _unvisited_in_dense_2879, frontier, level, level_idx, unvisited, _frontier_2852, finch_size(_frontier_alt_2866, 0), finch_size(G, 1))
                    end
                    __frontier_2852_in_dense_2915 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_9d8acf3f25be4005907c0100096d89ef(__frontier_2852_use_dense_2937, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_in_dense_2915)
                    __frontier_2852_use_dense_2937 = glam_release!(__frontier_2852_use_dense_2937, glam_args)
                else
                    _push_pull_condition_2865 = glam_release!(_push_pull_condition_2865, glam_args)
                    ___frontier_2852_alt_2913_size_2948 = glam_size(__frontier_2852_alt_2913, 0)
                    __G_T_2855_size_2949 = glam_size(_G_T_2855, 0)
                    __unvisited_alt_2877_stored_2950 = glam_dimension_size(_unvisited_alt_2877, 0)
                    __frontier_alt_2866_size_2951 = glam_size(_frontier_alt_2866, 0)
                    __frontier_2852_est_2953 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2852_use_dense_2947 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2947, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_a2b46af00b044863a9360480309f2a69(__G_T_2855_size_2949, __unvisited_alt_2877_stored_2950, __frontier_alt_2866_size_2951, __G_T_2855_stored_2952, ___frontier_2852_alt_2913_size_2948, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_est_2953, __frontier_2852_use_dense_2947)
                    ___frontier_2852_alt_2913_size_2948 = glam_release!(___frontier_2852_alt_2913_size_2948, glam_args)
                    __G_T_2855_size_2949 = glam_release!(__G_T_2855_size_2949, glam_args)
                    __frontier_2852_est_2953 = glam_release!(__frontier_2852_est_2953, glam_args)
                    __frontier_alt_2866_size_2951 = glam_release!(__frontier_alt_2866_size_2951, glam_args)
                    __unvisited_alt_2877_stored_2950 = glam_release!(__unvisited_alt_2877_stored_2950, glam_args)
                    if __frontier_2852_use_dense_2947[]
                        ___frontier_2852_alt_2913_nnz_count_2916 = glam_release!(___frontier_2852_alt_2913_nnz_count_2916, glam_args)
                        __frontier_2852_alt_2913 = glam_release!(__frontier_2852_alt_2913, glam_args)
                        __frontier_2852_alt_2913 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2855, 0), ))
                        ___frontier_2852_alt_2913_nnz_count_2916 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_5034 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ___frontier_2852_alt_2913_nnz_count_2916, ) = kernel_c478f9a684d94127b006fac886efd4c6(_frontier_alt_2866, _G_T_2855, _unvisited_alt_2877, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_alt_2913, ___frontier_2852_alt_2913_nnz_count_2916, _short_circuit_5034, finch_size(_frontier_alt_2866, 0), finch_size(_G_T_2855, 0))
                        __frontier_2852_use_dense_2947 = glam_release!(__frontier_2852_use_dense_2947, glam_args)
                        _short_circuit_5034 = glam_release!(_short_circuit_5034, glam_args)
                        ___frontier_2852_alt_2913_stored_2954 = glam_nnz(__frontier_2852_alt_2913, ___frontier_2852_alt_2913_nnz_count_2916, 0)
                        ___frontier_2852_alt_2913_size_2955 = glam_size(__frontier_2852_alt_2913, 0)
                        __frontier_2852_use_dense_2947 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2852_to_sparse_2956 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_to_sparse_2956, __frontier_2852_use_dense_2947, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_1272f5e6eebc497fbf7983d6053178f3(___frontier_2852_alt_2913_stored_2954, ___frontier_2852_alt_2913_size_2955, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_use_dense_2947, __frontier_2852_to_sparse_2956)
                        ___frontier_2852_alt_2913_size_2955 = glam_release!(___frontier_2852_alt_2913_size_2955, glam_args)
                        ___frontier_2852_alt_2913_stored_2954 = glam_release!(___frontier_2852_alt_2913_stored_2954, glam_args)
                        if __frontier_2852_to_sparse_2956[]
                            __frontier_2852_to_sparse_2956 = glam_release!(__frontier_2852_to_sparse_2956, glam_args)
                            _frontier_2852 = glam_release!(_frontier_2852, glam_args)
                            _frontier_2852 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2852_alt_2913, 0), ))
                            (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2947, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_668b8da0294c448487f8e89683e14633(__frontier_2852_alt_2913, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_use_dense_2947, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _frontier_2852, finch_size(__frontier_2852_alt_2913, 0))
                        else
                            __frontier_2852_to_sparse_2956 = glam_release!(__frontier_2852_to_sparse_2956, glam_args)
                        end
                    else
                        _frontier_2852 = glam_release!(_frontier_2852, glam_args)
                        _frontier_2852 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2855, 0), ))
                        _short_circuit_5094 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2947, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_ab38a939b0c347c9ac3a2e22c791b18a(_frontier_alt_2866, _G_T_2855, _unvisited_alt_2877, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2947, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _frontier_2852, _short_circuit_5094, finch_size(_frontier_alt_2866, 0), finch_size(_G_T_2855, 0))
                        _short_circuit_5094 = glam_release!(_short_circuit_5094, glam_args)
                    end
                    __frontier_2852_in_dense_2915 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_9d8acf3f25be4005907c0100096d89ef(__frontier_2852_use_dense_2947, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_in_dense_2915)
                    __frontier_2852_use_dense_2947 = glam_release!(__frontier_2852_use_dense_2947, glam_args)
                end
            end
        else
            _frontier_in_dense_2868 = glam_release!(_frontier_in_dense_2868, glam_args)
            _frontier_size_2897 = glam_size(frontier, 0)
            _frontier_stored_2898 = glam_dimension_size(frontier, 0)
            if _unvisited_in_dense_2879[]
                _unvisited_in_dense_2879 = glam_release!(_unvisited_in_dense_2879, glam_args)
                _unvisited_size_2896 = glam_size(unvisited, 0)
                _frontier_negated_2899 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _frontier_negated_2899, _unvisited_alt_2877, _unvisited_size_2896, G, frontier, level, level_idx, unvisited, ) = kernel_c792e5d7daa9439eaeada042aff74410(_frontier_size_2897, _frontier_stored_2898, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_size_2896, G, frontier, level, level_idx, unvisited, _frontier_negated_2899)
                _frontier_size_2897 = glam_release!(_frontier_size_2897, glam_args)
                _frontier_stored_2898 = glam_release!(_frontier_stored_2898, glam_args)
                _unvisited_stored_2900 = glam_nnz(unvisited, _unvisited_nnz_count_2880, 0)
                _unvisited_est_2901 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2895 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_use_dense_2895, G, frontier, level, level_idx, unvisited, ) = kernel_0351ac20003a488bbb53d068eed88b90(_unvisited_stored_2900, _frontier_negated_2899, _unvisited_size_2896, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, G, frontier, level, level_idx, unvisited, _unvisited_est_2901, _unvisited_use_dense_2895)
                _frontier_negated_2899 = glam_release!(_frontier_negated_2899, glam_args)
                _unvisited_est_2901 = glam_release!(_unvisited_est_2901, glam_args)
                _unvisited_size_2896 = glam_release!(_unvisited_size_2896, glam_args)
                _unvisited_stored_2900 = glam_release!(_unvisited_stored_2900, glam_args)
                if _unvisited_use_dense_2895[]
                    _unvisited_nnz_delta_5503 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2880, ) = kernel_9bfb109cb6b1477194074fdcb6a189ba(level, frontier, level_idx, unvisited, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, G, _unvisited_nnz_count_2880, _unvisited_nnz_delta_5503, finch_size(level, 0))
                    _unvisited_nnz_delta_5503 = glam_release!(_unvisited_nnz_delta_5503, glam_args)
                    _unvisited_use_dense_2895 = glam_release!(_unvisited_use_dense_2895, glam_args)
                    _unvisited_stored_2902 = glam_nnz(unvisited, _unvisited_nnz_count_2880, 0)
                    _unvisited_size_2903 = glam_size(unvisited, 0)
                    _unvisited_use_dense_2895 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2904 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_to_sparse_2904, _unvisited_use_dense_2895, G, frontier, level, level_idx, unvisited, ) = kernel_66725447cc584ff7881f9a67c7b15f82(_unvisited_stored_2902, _unvisited_size_2903, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_2895, _unvisited_to_sparse_2904)
                    _unvisited_size_2903 = glam_release!(_unvisited_size_2903, glam_args)
                    _unvisited_stored_2902 = glam_release!(_unvisited_stored_2902, glam_args)
                    if _unvisited_to_sparse_2904[]
                        _unvisited_to_sparse_2904 = glam_release!(_unvisited_to_sparse_2904, glam_args)
                        _unvisited_alt_2877 = glam_release!(_unvisited_alt_2877, glam_args)
                        _unvisited_alt_2877 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_use_dense_2895, G, frontier, level, level_idx, unvisited, ) = kernel_476de76bc049456c833aac0f8f88afac(unvisited, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_use_dense_2895, G, frontier, level, level_idx, _unvisited_alt_2877, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2904 = glam_release!(_unvisited_to_sparse_2904, glam_args)
                    end
                else
                    _unvisited_alt_2877 = glam_release!(_unvisited_alt_2877, glam_args)
                    _unvisited_alt_2877 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_use_dense_2895, G, frontier, level, level_idx, unvisited, ) = kernel_be0cf6854f31421ea86dd0f835c11e75(level, frontier, level_idx, unvisited, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_use_dense_2895, G, _unvisited_alt_2877, finch_size(level, 0))
                end
            else
                _unvisited_in_dense_2879 = glam_release!(_unvisited_in_dense_2879, glam_args)
                _unvisited_size_2905 = glam_size(unvisited, 0)
                _frontier_negated_2906 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _frontier_negated_2906, _unvisited_alt_2877, _unvisited_size_2905, G, frontier, level, level_idx, unvisited, ) = kernel_c792e5d7daa9439eaeada042aff74410(_frontier_size_2897, _frontier_stored_2898, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_size_2905, G, frontier, level, level_idx, unvisited, _frontier_negated_2906)
                _frontier_size_2897 = glam_release!(_frontier_size_2897, glam_args)
                _frontier_stored_2898 = glam_release!(_frontier_stored_2898, glam_args)
                __unvisited_alt_2877_stored_2907 = glam_dimension_size(_unvisited_alt_2877, 0)
                _unvisited_est_2908 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2895 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_use_dense_2895, G, frontier, level, level_idx, unvisited, ) = kernel_0351ac20003a488bbb53d068eed88b90(__unvisited_alt_2877_stored_2907, _frontier_negated_2906, _unvisited_size_2905, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, G, frontier, level, level_idx, unvisited, _unvisited_est_2908, _unvisited_use_dense_2895)
                __unvisited_alt_2877_stored_2907 = glam_release!(__unvisited_alt_2877_stored_2907, glam_args)
                _frontier_negated_2906 = glam_release!(_frontier_negated_2906, glam_args)
                _unvisited_est_2908 = glam_release!(_unvisited_est_2908, glam_args)
                _unvisited_size_2905 = glam_release!(_unvisited_size_2905, glam_args)
                if _unvisited_use_dense_2895[]
                    _unvisited_nnz_count_2880 = glam_release!(_unvisited_nnz_count_2880, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(level, 0), ))
                    _unvisited_nnz_count_2880 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2880, ) = kernel_6b9c36a3a2ae49618c33b1d5232924f6(level, frontier, level_idx, _unvisited_alt_2877, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, G, unvisited, _unvisited_nnz_count_2880, finch_size(level, 0))
                    _unvisited_use_dense_2895 = glam_release!(_unvisited_use_dense_2895, glam_args)
                    _unvisited_stored_2909 = glam_nnz(unvisited, _unvisited_nnz_count_2880, 0)
                    _unvisited_size_2910 = glam_size(unvisited, 0)
                    _unvisited_use_dense_2895 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2911 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_to_sparse_2911, _unvisited_use_dense_2895, G, frontier, level, level_idx, unvisited, ) = kernel_66725447cc584ff7881f9a67c7b15f82(_unvisited_stored_2909, _unvisited_size_2910, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_2895, _unvisited_to_sparse_2911)
                    _unvisited_size_2910 = glam_release!(_unvisited_size_2910, glam_args)
                    _unvisited_stored_2909 = glam_release!(_unvisited_stored_2909, glam_args)
                    if _unvisited_to_sparse_2911[]
                        _unvisited_to_sparse_2911 = glam_release!(_unvisited_to_sparse_2911, glam_args)
                        _unvisited_alt_2877 = glam_release!(_unvisited_alt_2877, glam_args)
                        _unvisited_alt_2877 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_use_dense_2895, G, frontier, level, level_idx, unvisited, ) = kernel_476de76bc049456c833aac0f8f88afac(unvisited, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_use_dense_2895, G, frontier, level, level_idx, _unvisited_alt_2877, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2911 = glam_release!(_unvisited_to_sparse_2911, glam_args)
                    end
                else
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_use_dense_2895, G, frontier, level, level_idx, unvisited, ) = kernel_84564ee271f34f6ba4cb901188f61f19(level, frontier, level_idx, _unvisited_alt_2877, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_use_dense_2895, G, unvisited, finch_size(level, 0))
                end
            end
            _unvisited_in_dense_2879 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, _unvisited_use_dense_2895, G, frontier, level, level_idx, unvisited, ) = kernel_931cc7b3baec49c9a005e405b9beb924(_unvisited_use_dense_2895, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_2879)
            _frontier_stored_2856 = glam_dimension_size(frontier, 0)
            _G_size_2857 = glam_size(G, 0)
            if _unvisited_use_dense_2895[]
                _unvisited_use_dense_2895 = glam_release!(_unvisited_use_dense_2895, glam_args)
                _unvisited_stored_2859 = glam_nnz(unvisited, _unvisited_nnz_count_2880, 0)
                __G_T_2855_size_2860 = glam_size(_G_T_2855, 0)
                _frontier_size_2862 = glam_size(frontier, 0)
                _push_pull_cost_2863 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2864 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2865 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _push_pull_condition_2865, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_58abe113fd984057908479579e1bd58b(_frontier_stored_2856, _G_size_2857, _G_stored_2858, _unvisited_stored_2859, __G_T_2855_size_2860, __G_T_2855_stored_2861, _frontier_size_2862, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _push_pull_cost_2863, _push_pull_cost_2864, _push_pull_condition_2865)
                __G_T_2855_size_2860 = glam_release!(__G_T_2855_size_2860, glam_args)
                _G_size_2857 = glam_release!(_G_size_2857, glam_args)
                _frontier_size_2862 = glam_release!(_frontier_size_2862, glam_args)
                _frontier_stored_2856 = glam_release!(_frontier_stored_2856, glam_args)
                _push_pull_cost_2863 = glam_release!(_push_pull_cost_2863, glam_args)
                _push_pull_cost_2864 = glam_release!(_push_pull_cost_2864, glam_args)
                _unvisited_stored_2859 = glam_release!(_unvisited_stored_2859, glam_args)
                if _push_pull_condition_2865[]
                    _push_pull_condition_2865 = glam_release!(_push_pull_condition_2865, glam_args)
                    ___frontier_2852_alt_2913_size_2958 = glam_size(__frontier_2852_alt_2913, 0)
                    _frontier_stored_2959 = glam_dimension_size(frontier, 0)
                    _G_size_2960 = glam_size(G, 0)
                    _unvisited_stored_2962 = glam_nnz(unvisited, _unvisited_nnz_count_2880, 0)
                    __frontier_2852_est_2963 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2852_use_dense_2957 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2957, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_b262b71f9014413db2bd3a8b97931a8d(_frontier_stored_2959, _G_size_2960, _G_stored_2961, _unvisited_stored_2962, ___frontier_2852_alt_2913_size_2958, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_est_2963, __frontier_2852_use_dense_2957)
                    ___frontier_2852_alt_2913_size_2958 = glam_release!(___frontier_2852_alt_2913_size_2958, glam_args)
                    __frontier_2852_est_2963 = glam_release!(__frontier_2852_est_2963, glam_args)
                    _G_size_2960 = glam_release!(_G_size_2960, glam_args)
                    _frontier_stored_2959 = glam_release!(_frontier_stored_2959, glam_args)
                    _unvisited_stored_2962 = glam_release!(_unvisited_stored_2962, glam_args)
                    if __frontier_2852_use_dense_2957[]
                        ___frontier_2852_alt_2913_nnz_count_2916 = glam_release!(___frontier_2852_alt_2913_nnz_count_2916, glam_args)
                        __frontier_2852_alt_2913 = glam_release!(__frontier_2852_alt_2913, glam_args)
                        __frontier_2852_alt_2913 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2852_alt_2913_nnz_count_2916 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ___frontier_2852_alt_2913_nnz_count_2916, ) = kernel_f7b7cac85d364b5c80a6a011040e717a(frontier, G, unvisited, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, level, level_idx, __frontier_2852_alt_2913, ___frontier_2852_alt_2913_nnz_count_2916, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_2852_use_dense_2957 = glam_release!(__frontier_2852_use_dense_2957, glam_args)
                        ___frontier_2852_alt_2913_stored_2964 = glam_nnz(__frontier_2852_alt_2913, ___frontier_2852_alt_2913_nnz_count_2916, 0)
                        ___frontier_2852_alt_2913_size_2965 = glam_size(__frontier_2852_alt_2913, 0)
                        __frontier_2852_use_dense_2957 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2852_to_sparse_2966 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_to_sparse_2966, __frontier_2852_use_dense_2957, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_1272f5e6eebc497fbf7983d6053178f3(___frontier_2852_alt_2913_stored_2964, ___frontier_2852_alt_2913_size_2965, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_use_dense_2957, __frontier_2852_to_sparse_2966)
                        ___frontier_2852_alt_2913_size_2965 = glam_release!(___frontier_2852_alt_2913_size_2965, glam_args)
                        ___frontier_2852_alt_2913_stored_2964 = glam_release!(___frontier_2852_alt_2913_stored_2964, glam_args)
                        if __frontier_2852_to_sparse_2966[]
                            __frontier_2852_to_sparse_2966 = glam_release!(__frontier_2852_to_sparse_2966, glam_args)
                            _frontier_2852 = glam_release!(_frontier_2852, glam_args)
                            _frontier_2852 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2852_alt_2913, 0), ))
                            (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2957, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_668b8da0294c448487f8e89683e14633(__frontier_2852_alt_2913, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_use_dense_2957, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _frontier_2852, finch_size(__frontier_2852_alt_2913, 0))
                        else
                            __frontier_2852_to_sparse_2966 = glam_release!(__frontier_2852_to_sparse_2966, glam_args)
                        end
                    else
                        _frontier_2852 = glam_release!(_frontier_2852, glam_args)
                        _frontier_2852 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2957, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_d0f7ef629f0644c58bfef358f4d19c4a(frontier, G, unvisited, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2957, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, level, level_idx, _frontier_2852, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    __frontier_2852_in_dense_2915 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_9d8acf3f25be4005907c0100096d89ef(__frontier_2852_use_dense_2957, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_in_dense_2915)
                    __frontier_2852_use_dense_2957 = glam_release!(__frontier_2852_use_dense_2957, glam_args)
                else
                    _push_pull_condition_2865 = glam_release!(_push_pull_condition_2865, glam_args)
                    ___frontier_2852_alt_2913_size_2968 = glam_size(__frontier_2852_alt_2913, 0)
                    __G_T_2855_size_2969 = glam_size(_G_T_2855, 0)
                    _unvisited_stored_2970 = glam_nnz(unvisited, _unvisited_nnz_count_2880, 0)
                    _frontier_stored_2971 = glam_dimension_size(frontier, 0)
                    _frontier_size_2973 = glam_size(frontier, 0)
                    __frontier_2852_est_2974 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2852_use_dense_2967 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2967, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_8ad37f3ff5244d918be6726a306abcb5(__G_T_2855_size_2969, _unvisited_stored_2970, _frontier_stored_2971, __G_T_2855_stored_2972, _frontier_size_2973, ___frontier_2852_alt_2913_size_2968, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_est_2974, __frontier_2852_use_dense_2967)
                    ___frontier_2852_alt_2913_size_2968 = glam_release!(___frontier_2852_alt_2913_size_2968, glam_args)
                    __G_T_2855_size_2969 = glam_release!(__G_T_2855_size_2969, glam_args)
                    __frontier_2852_est_2974 = glam_release!(__frontier_2852_est_2974, glam_args)
                    _frontier_size_2973 = glam_release!(_frontier_size_2973, glam_args)
                    _frontier_stored_2971 = glam_release!(_frontier_stored_2971, glam_args)
                    _unvisited_stored_2970 = glam_release!(_unvisited_stored_2970, glam_args)
                    if __frontier_2852_use_dense_2967[]
                        ___frontier_2852_alt_2913_nnz_count_2916 = glam_release!(___frontier_2852_alt_2913_nnz_count_2916, glam_args)
                        __frontier_2852_alt_2913 = glam_release!(__frontier_2852_alt_2913, glam_args)
                        __frontier_2852_alt_2913 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2855, 0), ))
                        ___frontier_2852_alt_2913_nnz_count_2916 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_6563 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ___frontier_2852_alt_2913_nnz_count_2916, ) = kernel_ca09542af86247af89cf2f13f460693d(frontier, _G_T_2855, unvisited, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, level, level_idx, __frontier_2852_alt_2913, ___frontier_2852_alt_2913_nnz_count_2916, _short_circuit_6563, finch_size(frontier, 0), finch_size(_G_T_2855, 0))
                        __frontier_2852_use_dense_2967 = glam_release!(__frontier_2852_use_dense_2967, glam_args)
                        _short_circuit_6563 = glam_release!(_short_circuit_6563, glam_args)
                        ___frontier_2852_alt_2913_stored_2975 = glam_nnz(__frontier_2852_alt_2913, ___frontier_2852_alt_2913_nnz_count_2916, 0)
                        ___frontier_2852_alt_2913_size_2976 = glam_size(__frontier_2852_alt_2913, 0)
                        __frontier_2852_use_dense_2967 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2852_to_sparse_2977 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_to_sparse_2977, __frontier_2852_use_dense_2967, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_1272f5e6eebc497fbf7983d6053178f3(___frontier_2852_alt_2913_stored_2975, ___frontier_2852_alt_2913_size_2976, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_use_dense_2967, __frontier_2852_to_sparse_2977)
                        ___frontier_2852_alt_2913_size_2976 = glam_release!(___frontier_2852_alt_2913_size_2976, glam_args)
                        ___frontier_2852_alt_2913_stored_2975 = glam_release!(___frontier_2852_alt_2913_stored_2975, glam_args)
                        if __frontier_2852_to_sparse_2977[]
                            __frontier_2852_to_sparse_2977 = glam_release!(__frontier_2852_to_sparse_2977, glam_args)
                            _frontier_2852 = glam_release!(_frontier_2852, glam_args)
                            _frontier_2852 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2852_alt_2913, 0), ))
                            (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2967, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_668b8da0294c448487f8e89683e14633(__frontier_2852_alt_2913, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_use_dense_2967, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _frontier_2852, finch_size(__frontier_2852_alt_2913, 0))
                        else
                            __frontier_2852_to_sparse_2977 = glam_release!(__frontier_2852_to_sparse_2977, glam_args)
                        end
                    else
                        _frontier_2852 = glam_release!(_frontier_2852, glam_args)
                        _frontier_2852 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2855, 0), ))
                        _short_circuit_6623 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2967, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_2caa33181dcd4adfa86b991d94997975(frontier, _G_T_2855, unvisited, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2967, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, level, level_idx, _frontier_2852, _short_circuit_6623, finch_size(frontier, 0), finch_size(_G_T_2855, 0))
                        _short_circuit_6623 = glam_release!(_short_circuit_6623, glam_args)
                    end
                    __frontier_2852_in_dense_2915 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_9d8acf3f25be4005907c0100096d89ef(__frontier_2852_use_dense_2967, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_in_dense_2915)
                    __frontier_2852_use_dense_2967 = glam_release!(__frontier_2852_use_dense_2967, glam_args)
                end
            else
                _unvisited_use_dense_2895 = glam_release!(_unvisited_use_dense_2895, glam_args)
                _unvisited_stored_2859 = glam_dimension_size(_unvisited_alt_2877, 0)
                __G_T_2855_size_2860 = glam_size(_G_T_2855, 0)
                _frontier_size_2862 = glam_size(frontier, 0)
                _push_pull_cost_2863 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2864 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2865 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _push_pull_condition_2865, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_58abe113fd984057908479579e1bd58b(_frontier_stored_2856, _G_size_2857, _G_stored_2858, _unvisited_stored_2859, __G_T_2855_size_2860, __G_T_2855_stored_2861, _frontier_size_2862, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _push_pull_cost_2863, _push_pull_cost_2864, _push_pull_condition_2865)
                __G_T_2855_size_2860 = glam_release!(__G_T_2855_size_2860, glam_args)
                _G_size_2857 = glam_release!(_G_size_2857, glam_args)
                _frontier_size_2862 = glam_release!(_frontier_size_2862, glam_args)
                _frontier_stored_2856 = glam_release!(_frontier_stored_2856, glam_args)
                _push_pull_cost_2863 = glam_release!(_push_pull_cost_2863, glam_args)
                _push_pull_cost_2864 = glam_release!(_push_pull_cost_2864, glam_args)
                _unvisited_stored_2859 = glam_release!(_unvisited_stored_2859, glam_args)
                if _push_pull_condition_2865[]
                    _push_pull_condition_2865 = glam_release!(_push_pull_condition_2865, glam_args)
                    ___frontier_2852_alt_2913_size_2979 = glam_size(__frontier_2852_alt_2913, 0)
                    _frontier_stored_2980 = glam_dimension_size(frontier, 0)
                    _G_size_2981 = glam_size(G, 0)
                    __unvisited_alt_2877_stored_2983 = glam_dimension_size(_unvisited_alt_2877, 0)
                    __frontier_2852_est_2984 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2852_use_dense_2978 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2978, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_1bb5b9939d5c4d978775ba0382c3fd7f(_frontier_stored_2980, _G_size_2981, _G_stored_2982, __unvisited_alt_2877_stored_2983, ___frontier_2852_alt_2913_size_2979, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_est_2984, __frontier_2852_use_dense_2978)
                    ___frontier_2852_alt_2913_size_2979 = glam_release!(___frontier_2852_alt_2913_size_2979, glam_args)
                    __frontier_2852_est_2984 = glam_release!(__frontier_2852_est_2984, glam_args)
                    __unvisited_alt_2877_stored_2983 = glam_release!(__unvisited_alt_2877_stored_2983, glam_args)
                    _G_size_2981 = glam_release!(_G_size_2981, glam_args)
                    _frontier_stored_2980 = glam_release!(_frontier_stored_2980, glam_args)
                    if __frontier_2852_use_dense_2978[]
                        ___frontier_2852_alt_2913_nnz_count_2916 = glam_release!(___frontier_2852_alt_2913_nnz_count_2916, glam_args)
                        __frontier_2852_alt_2913 = glam_release!(__frontier_2852_alt_2913, glam_args)
                        __frontier_2852_alt_2913 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2852_alt_2913_nnz_count_2916 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ___frontier_2852_alt_2913_nnz_count_2916, ) = kernel_1619f7022c9c444cbdc9423345624fd1(frontier, G, _unvisited_alt_2877, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_in_dense_2879, level, level_idx, unvisited, __frontier_2852_alt_2913, ___frontier_2852_alt_2913_nnz_count_2916, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_2852_use_dense_2978 = glam_release!(__frontier_2852_use_dense_2978, glam_args)
                        ___frontier_2852_alt_2913_stored_2985 = glam_nnz(__frontier_2852_alt_2913, ___frontier_2852_alt_2913_nnz_count_2916, 0)
                        ___frontier_2852_alt_2913_size_2986 = glam_size(__frontier_2852_alt_2913, 0)
                        __frontier_2852_use_dense_2978 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2852_to_sparse_2987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_to_sparse_2987, __frontier_2852_use_dense_2978, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_1272f5e6eebc497fbf7983d6053178f3(___frontier_2852_alt_2913_stored_2985, ___frontier_2852_alt_2913_size_2986, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_use_dense_2978, __frontier_2852_to_sparse_2987)
                        ___frontier_2852_alt_2913_size_2986 = glam_release!(___frontier_2852_alt_2913_size_2986, glam_args)
                        ___frontier_2852_alt_2913_stored_2985 = glam_release!(___frontier_2852_alt_2913_stored_2985, glam_args)
                        if __frontier_2852_to_sparse_2987[]
                            __frontier_2852_to_sparse_2987 = glam_release!(__frontier_2852_to_sparse_2987, glam_args)
                            _frontier_2852 = glam_release!(_frontier_2852, glam_args)
                            _frontier_2852 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2852_alt_2913, 0), ))
                            (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2978, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_668b8da0294c448487f8e89683e14633(__frontier_2852_alt_2913, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_use_dense_2978, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _frontier_2852, finch_size(__frontier_2852_alt_2913, 0))
                        else
                            __frontier_2852_to_sparse_2987 = glam_release!(__frontier_2852_to_sparse_2987, glam_args)
                        end
                    else
                        _frontier_2852 = glam_release!(_frontier_2852, glam_args)
                        _frontier_2852 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2978, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_672be6b8598349f3bd8503eaae74c363(frontier, G, _unvisited_alt_2877, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2978, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_alt_2866, _unvisited_in_dense_2879, level, level_idx, unvisited, _frontier_2852, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    __frontier_2852_in_dense_2915 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_9d8acf3f25be4005907c0100096d89ef(__frontier_2852_use_dense_2978, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_in_dense_2915)
                    __frontier_2852_use_dense_2978 = glam_release!(__frontier_2852_use_dense_2978, glam_args)
                else
                    _push_pull_condition_2865 = glam_release!(_push_pull_condition_2865, glam_args)
                    ___frontier_2852_alt_2913_size_2989 = glam_size(__frontier_2852_alt_2913, 0)
                    __G_T_2855_size_2990 = glam_size(_G_T_2855, 0)
                    __unvisited_alt_2877_stored_2991 = glam_dimension_size(_unvisited_alt_2877, 0)
                    _frontier_stored_2992 = glam_dimension_size(frontier, 0)
                    _frontier_size_2994 = glam_size(frontier, 0)
                    __frontier_2852_est_2995 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2852_use_dense_2988 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2988, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_021f026475904c798cee8723ebcc8f00(__G_T_2855_size_2990, __unvisited_alt_2877_stored_2991, _frontier_stored_2992, __G_T_2855_stored_2993, _frontier_size_2994, ___frontier_2852_alt_2913_size_2989, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_est_2995, __frontier_2852_use_dense_2988)
                    ___frontier_2852_alt_2913_size_2989 = glam_release!(___frontier_2852_alt_2913_size_2989, glam_args)
                    __G_T_2855_size_2990 = glam_release!(__G_T_2855_size_2990, glam_args)
                    __frontier_2852_est_2995 = glam_release!(__frontier_2852_est_2995, glam_args)
                    __unvisited_alt_2877_stored_2991 = glam_release!(__unvisited_alt_2877_stored_2991, glam_args)
                    _frontier_size_2994 = glam_release!(_frontier_size_2994, glam_args)
                    _frontier_stored_2992 = glam_release!(_frontier_stored_2992, glam_args)
                    if __frontier_2852_use_dense_2988[]
                        ___frontier_2852_alt_2913_nnz_count_2916 = glam_release!(___frontier_2852_alt_2913_nnz_count_2916, glam_args)
                        __frontier_2852_alt_2913 = glam_release!(__frontier_2852_alt_2913, glam_args)
                        __frontier_2852_alt_2913 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2855, 0), ))
                        ___frontier_2852_alt_2913_nnz_count_2916 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_7347 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ___frontier_2852_alt_2913_nnz_count_2916, ) = kernel_344389ec9c7641efa2bc183c371878fd(frontier, _G_T_2855, _unvisited_alt_2877, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_in_dense_2879, G, level, level_idx, unvisited, __frontier_2852_alt_2913, ___frontier_2852_alt_2913_nnz_count_2916, _short_circuit_7347, finch_size(frontier, 0), finch_size(_G_T_2855, 0))
                        __frontier_2852_use_dense_2988 = glam_release!(__frontier_2852_use_dense_2988, glam_args)
                        _short_circuit_7347 = glam_release!(_short_circuit_7347, glam_args)
                        ___frontier_2852_alt_2913_stored_2996 = glam_nnz(__frontier_2852_alt_2913, ___frontier_2852_alt_2913_nnz_count_2916, 0)
                        ___frontier_2852_alt_2913_size_2997 = glam_size(__frontier_2852_alt_2913, 0)
                        __frontier_2852_use_dense_2988 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2852_to_sparse_2998 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_to_sparse_2998, __frontier_2852_use_dense_2988, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_1272f5e6eebc497fbf7983d6053178f3(___frontier_2852_alt_2913_stored_2996, ___frontier_2852_alt_2913_size_2997, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_use_dense_2988, __frontier_2852_to_sparse_2998)
                        ___frontier_2852_alt_2913_size_2997 = glam_release!(___frontier_2852_alt_2913_size_2997, glam_args)
                        ___frontier_2852_alt_2913_stored_2996 = glam_release!(___frontier_2852_alt_2913_stored_2996, glam_args)
                        if __frontier_2852_to_sparse_2998[]
                            __frontier_2852_to_sparse_2998 = glam_release!(__frontier_2852_to_sparse_2998, glam_args)
                            _frontier_2852 = glam_release!(_frontier_2852, glam_args)
                            _frontier_2852 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2852_alt_2913, 0), ))
                            (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2988, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_668b8da0294c448487f8e89683e14633(__frontier_2852_alt_2913, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_use_dense_2988, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _frontier_2852, finch_size(__frontier_2852_alt_2913, 0))
                        else
                            __frontier_2852_to_sparse_2998 = glam_release!(__frontier_2852_to_sparse_2998, glam_args)
                        end
                    else
                        _frontier_2852 = glam_release!(_frontier_2852, glam_args)
                        _frontier_2852 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2855, 0), ))
                        _short_circuit_7407 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2988, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_5d237c8f3d74413ba3257828ac90e811(frontier, _G_T_2855, _unvisited_alt_2877, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_use_dense_2988, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_alt_2866, _unvisited_in_dense_2879, G, level, level_idx, unvisited, _frontier_2852, _short_circuit_7407, finch_size(frontier, 0), finch_size(_G_T_2855, 0))
                        _short_circuit_7407 = glam_release!(_short_circuit_7407, glam_args)
                    end
                    __frontier_2852_in_dense_2915 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_9d8acf3f25be4005907c0100096d89ef(__frontier_2852_use_dense_2988, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_2852_in_dense_2915)
                    __frontier_2852_use_dense_2988 = glam_release!(__frontier_2852_use_dense_2988, glam_args)
                end
            end
        end
        __frontier_alt_2866_size_2871 = glam_size(_frontier_alt_2866, 0)
        if __frontier_2852_in_dense_2915[]
            __frontier_2852_stored_2872 = glam_nnz(__frontier_2852_alt_2913, ___frontier_2852_alt_2913_nnz_count_2916, 0)
            _frontier_est_2873 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_2870 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _frontier_use_dense_2870, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_842e56e7d2d94f21a1051f911691420b(__frontier_2852_stored_2872, __frontier_alt_2866_size_2871, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _frontier_est_2873, _frontier_use_dense_2870)
            __frontier_2852_stored_2872 = glam_release!(__frontier_2852_stored_2872, glam_args)
            __frontier_alt_2866_size_2871 = glam_release!(__frontier_alt_2866_size_2871, glam_args)
            _frontier_est_2873 = glam_release!(_frontier_est_2873, glam_args)
            if _frontier_use_dense_2870[]
                __frontier_alt_2866_nnz_count_2869 = glam_release!(__frontier_alt_2866_nnz_count_2869, glam_args)
                _frontier_alt_2866 = glam_release!(_frontier_alt_2866, glam_args)
                _frontier_alt_2866 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_2852_alt_2913, 0), ))
                __frontier_alt_2866_nnz_count_2869 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_alt_2866_nnz_count_2869, ) = kernel_4f656315c3dd432693683861cbc4b93c(__frontier_2852_alt_2913, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _frontier_alt_2866, __frontier_alt_2866_nnz_count_2869, finch_size(__frontier_2852_alt_2913, 0))
                _frontier_use_dense_2870 = glam_release!(_frontier_use_dense_2870, glam_args)
                __frontier_alt_2866_stored_2874 = glam_nnz(_frontier_alt_2866, __frontier_alt_2866_nnz_count_2869, 0)
                __frontier_alt_2866_size_2875 = glam_size(_frontier_alt_2866, 0)
                _frontier_use_dense_2870 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_2876 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _frontier_to_sparse_2876, _frontier_use_dense_2870, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_15743789040345e9a09f3f593903e2fd(__frontier_alt_2866_stored_2874, __frontier_alt_2866_size_2875, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _frontier_use_dense_2870, _frontier_to_sparse_2876)
                __frontier_alt_2866_size_2875 = glam_release!(__frontier_alt_2866_size_2875, glam_args)
                __frontier_alt_2866_stored_2874 = glam_release!(__frontier_alt_2866_stored_2874, glam_args)
                if _frontier_to_sparse_2876[]
                    _frontier_to_sparse_2876 = glam_release!(_frontier_to_sparse_2876, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2852_alt_2913, 0), ))
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _frontier_use_dense_2870, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_55ccdfa0615642a09f1f65300b179844(__frontier_2852_alt_2913, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _frontier_use_dense_2870, _unvisited_alt_2877, _unvisited_in_dense_2879, G, level, level_idx, unvisited, frontier, finch_size(__frontier_2852_alt_2913, 0))
                else
                    _frontier_to_sparse_2876 = glam_release!(_frontier_to_sparse_2876, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2852_alt_2913, 0), ))
                (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _frontier_use_dense_2870, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_55ccdfa0615642a09f1f65300b179844(__frontier_2852_alt_2913, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _frontier_use_dense_2870, _unvisited_alt_2877, _unvisited_in_dense_2879, G, level, level_idx, unvisited, frontier, finch_size(__frontier_2852_alt_2913, 0))
            end
        else
            __frontier_2852_stored_2872 = glam_dimension_size(_frontier_2852, 0)
            _frontier_est_2873 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_2870 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _frontier_use_dense_2870, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_842e56e7d2d94f21a1051f911691420b(__frontier_2852_stored_2872, __frontier_alt_2866_size_2871, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _frontier_est_2873, _frontier_use_dense_2870)
            __frontier_2852_stored_2872 = glam_release!(__frontier_2852_stored_2872, glam_args)
            __frontier_alt_2866_size_2871 = glam_release!(__frontier_alt_2866_size_2871, glam_args)
            _frontier_est_2873 = glam_release!(_frontier_est_2873, glam_args)
            if _frontier_use_dense_2870[]
                __frontier_alt_2866_nnz_count_2869 = glam_release!(__frontier_alt_2866_nnz_count_2869, glam_args)
                _frontier_alt_2866 = glam_release!(_frontier_alt_2866, glam_args)
                _frontier_alt_2866 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_2852, 0), ))
                __frontier_alt_2866_nnz_count_2869 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, __frontier_alt_2866_nnz_count_2869, ) = kernel_a2a05cb866094fb5ae6a05c8728e3d56(_frontier_2852, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _frontier_alt_2866, __frontier_alt_2866_nnz_count_2869, finch_size(_frontier_2852, 0))
                _frontier_use_dense_2870 = glam_release!(_frontier_use_dense_2870, glam_args)
                __frontier_alt_2866_stored_2874 = glam_nnz(_frontier_alt_2866, __frontier_alt_2866_nnz_count_2869, 0)
                __frontier_alt_2866_size_2875 = glam_size(_frontier_alt_2866, 0)
                _frontier_use_dense_2870 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_2876 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _frontier_to_sparse_2876, _frontier_use_dense_2870, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_15743789040345e9a09f3f593903e2fd(__frontier_alt_2866_stored_2874, __frontier_alt_2866_size_2875, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, _frontier_use_dense_2870, _frontier_to_sparse_2876)
                __frontier_alt_2866_size_2875 = glam_release!(__frontier_alt_2866_size_2875, glam_args)
                __frontier_alt_2866_stored_2874 = glam_release!(__frontier_alt_2866_stored_2874, glam_args)
                if _frontier_to_sparse_2876[]
                    _frontier_to_sparse_2876 = glam_release!(_frontier_to_sparse_2876, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_2866, 0), ))
                    (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _frontier_use_dense_2870, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_81609e989523410bb52e369d286f2907(_frontier_alt_2866, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_use_dense_2870, _unvisited_alt_2877, _unvisited_in_dense_2879, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_2866, 0))
                else
                    _frontier_to_sparse_2876 = glam_release!(_frontier_to_sparse_2876, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_2852, 0), ))
                (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _frontier_use_dense_2870, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_8811c8a8f1f8434c8ab446d2d848c531(_frontier_2852, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_alt_2866, _frontier_use_dense_2870, _unvisited_alt_2877, _unvisited_in_dense_2879, G, level, level_idx, unvisited, frontier, finch_size(_frontier_2852, 0))
            end
        end
        _frontier_in_dense_2868 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _frontier_in_dense_2868, _frontier_use_dense_2870, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, ) = kernel_bf171467666e4af2a234af6323c881f0(_frontier_use_dense_2870, level_idx, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, unvisited, _frontier_in_dense_2868)
        if _frontier_use_dense_2870[]
            _frontier_use_dense_2870 = glam_release!(_frontier_use_dense_2870, glam_args)
            __frontier_alt_2866_stored_2999 = glam_nnz(_frontier_alt_2866, __frontier_alt_2866_nnz_count_2869, 0)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _frontier_in_dense_2868, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_b5526caa205740f0a9a3ba32031003a4(__frontier_alt_2866_stored_2999, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _frontier_in_dense_2868, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, nonempty)
            __frontier_alt_2866_stored_2999 = glam_release!(__frontier_alt_2866_stored_2999, glam_args)
        else
            _frontier_use_dense_2870 = glam_release!(_frontier_use_dense_2870, glam_args)
            _frontier_stored_3000 = glam_dimension_size(frontier, 0)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _frontier_in_dense_2868, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_b5526caa205740f0a9a3ba32031003a4(_frontier_stored_3000, __G_T_2855_stored_2861, __G_T_2855_stored_2932, __G_T_2855_stored_2952, __G_T_2855_stored_2972, __G_T_2855_stored_2993, __frontier_2852_alt_2913, __frontier_2852_in_dense_2915, _G_T_2855, _G_stored_2858, _G_stored_2921, _G_stored_2941, _G_stored_2961, _G_stored_2982, _frontier_2852, _frontier_alt_2866, _frontier_in_dense_2868, _unvisited_alt_2877, _unvisited_in_dense_2879, G, frontier, level, level_idx, unvisited, nonempty)
            _frontier_stored_3000 = glam_release!(_frontier_stored_3000, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_2852_alt_2913_nnz_count_2916 = glam_release!(___frontier_2852_alt_2913_nnz_count_2916, glam_args)
    __G_T_2855_stored_2861 = glam_release!(__G_T_2855_stored_2861, glam_args)
    __G_T_2855_stored_2932 = glam_release!(__G_T_2855_stored_2932, glam_args)
    __G_T_2855_stored_2952 = glam_release!(__G_T_2855_stored_2952, glam_args)
    __G_T_2855_stored_2972 = glam_release!(__G_T_2855_stored_2972, glam_args)
    __G_T_2855_stored_2993 = glam_release!(__G_T_2855_stored_2993, glam_args)
    __frontier_2852_alt_2913 = glam_release!(__frontier_2852_alt_2913, glam_args)
    __frontier_alt_2866_nnz_count_2869 = glam_release!(__frontier_alt_2866_nnz_count_2869, glam_args)
    _G_T_2855 = glam_release!(_G_T_2855, glam_args)
    _G_stored_2858 = glam_release!(_G_stored_2858, glam_args)
    _G_stored_2921 = glam_release!(_G_stored_2921, glam_args)
    _G_stored_2941 = glam_release!(_G_stored_2941, glam_args)
    _G_stored_2961 = glam_release!(_G_stored_2961, glam_args)
    _G_stored_2982 = glam_release!(_G_stored_2982, glam_args)
    _frontier_2852 = glam_release!(_frontier_2852, glam_args)
    _frontier_alt_2866 = glam_release!(_frontier_alt_2866, glam_args)
    _unvisited_alt_2877 = glam_release!(_unvisited_alt_2877, glam_args)
    _unvisited_nnz_count_2880 = glam_release!(_unvisited_nnz_count_2880, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_2868[]
        _frontier_in_dense_2868 = glam_release!(_frontier_in_dense_2868, glam_args)
    else
        _frontier_in_dense_2868 = glam_release!(_frontier_in_dense_2868, glam_args)
    end
    _unvisited_in_alt_2912 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_2852_in_dense_2915, _unvisited_in_alt_2912, level, ) = kernel_e8e3e580da774aa28b0b548bc7df2eae(_unvisited_in_dense_2879, __frontier_2852_in_dense_2915, level, _unvisited_in_alt_2912)
    _unvisited_in_dense_2879 = glam_release!(_unvisited_in_dense_2879, glam_args)
    if _unvisited_in_alt_2912[]
        _unvisited_in_alt_2912 = glam_release!(_unvisited_in_alt_2912, glam_args)
    else
        _unvisited_in_alt_2912 = glam_release!(_unvisited_in_alt_2912, glam_args)
    end
    if __frontier_2852_in_dense_2915[]
        __frontier_2852_in_dense_2915 = glam_release!(__frontier_2852_in_dense_2915, glam_args)
    else
        __frontier_2852_in_dense_2915 = glam_release!(__frontier_2852_in_dense_2915, glam_args)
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
