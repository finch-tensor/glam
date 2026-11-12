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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#2944 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: G, frontier, level, level_idx, nonempty, unvisited, #unvisited_nnz_count#2944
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
    Finch.@finch_kernel function kernel_fa6a7b274ff04d0ea7e5ba8d670e7d66_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v9)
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

function kernel_fa6a7b274ff04d0ea7e5ba8d670e7d66(v0, v1, v2, v3, v4, v5, v6, v7, v9)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_fa6a7b274ff04d0ea7e5ba8d670e7d66_scalars(v0, glam_s_v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v9)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2932 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, #G_T#2919, #G_stored#2922, #frontier#2916, #frontier_alt#2930, #frontier_in_dense#2932, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_40a26d17bbf24f1fa0d0243d90c11ffe_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := false
        return v0,v1,v2,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_40a26d17bbf24f1fa0d0243d90c11ffe(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_40a26d17bbf24f1fa0d0243d90c11ffe_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 2
# arguments: ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2932 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, #G_T#2919, #G_stored#2922, #frontier#2916, #frontier_alt#2930, #frontier_in_dense#2932, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_297e9c01c3b0439f9cc2c1a5315bb559_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := true
        return v0,v1,v2,v3,v4,v5,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_297e9c01c3b0439f9cc2c1a5315bb559(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_297e9c01c3b0439f9cc2c1a5315bb559_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 3
# arguments: ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2932 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #frontier#2916, #frontier_alt#2930, #frontier_in_dense#2932, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_3db8b3287ea645b7b70e84601efc9db2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := false
        return v0,v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_3db8b3287ea645b7b70e84601efc9db2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_3db8b3287ea645b7b70e84601efc9db2_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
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
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_a55af95603d64ca7982bb7421cb90400_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v32 = 1:v21
            v0[v32] |= (v1[v32] * v2[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v16,v17,v18,v19,v0,v2,v20
    end
end)

function kernel_a55af95603d64ca7982bb7421cb90400(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_a55af95603d64ca7982bb7421cb90400_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21)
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
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 5
# arguments: #unvisited_stored#2948 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2930_size#2947 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#2946 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#2949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2945 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_use_dense#2945, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_688212701cf94a34ae10b3618d48a773_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min(min(v0[],max(v1[],1)),v2[])
        v24[] := (v23[] > (0.04 * v2[]))
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v24,v18,v19,v20,v21,v22
    end
end)

function kernel_688212701cf94a34ae10b3618d48a773(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_688212701cf94a34ae10b3618d48a773_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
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

# block kernel 6
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_count#2944 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#3425 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2944
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
    Finch.@finch_kernel function kernel_68ce9b29c7d4417c86c09997a5efa25c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= 0
        for v33 = 1:v22
            v21[] += Finch.and(v0[v33],v1[v33])
        end
        v20[] += -(v21[])
        for v34 = 1:v22
            v0[v34] &= !(v1[v34])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18,v19,v0,v20
    end
end)

function kernel_68ce9b29c7d4417c86c09997a5efa25c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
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
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_68ce9b29c7d4417c86c09997a5efa25c_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v18, glam_s_v19, glam_s_v20, glam_s_v21, v22)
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
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 7
# arguments: #unvisited_stored#2950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2951 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2945 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2952 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_to_sparse#2952, #unvisited_use_dense#2945, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_20625991b96b479fac7ed1a196f6413b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := (v0[] > (0.04 * v1[]))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v23,v22,v17,v18,v19,v20,v21
    end
end)

function kernel_20625991b96b479fac7ed1a196f6413b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_20625991b96b479fac7ed1a196f6413b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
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

# block kernel 8
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2945 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_use_dense#2945, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_539e8bf814c5424a9634386d949d7406_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

function kernel_539e8bf814c5424a9634386d949d7406(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_539e8bf814c5424a9634386d949d7406_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21)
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

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2945 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_use_dense#2945, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_cf4068316b9e413b929ee3068f96d87f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

function kernel_cf4068316b9e413b929ee3068f96d87f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_cf4068316b9e413b929ee3068f96d87f_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21)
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
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 10
# arguments: ##unvisited_alt#2941_stored#2954 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2930_size#2947 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#2953 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#2955 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2945 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_use_dense#2945, G, frontier, level, level_idx, unvisited
# reuses kernel_688212701cf94a34ae10b3618d48a773

# block kernel 11
# arguments: #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#2944 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2944
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
    Finch.@finch_kernel function kernel_1ac40f55770542d99c8c3f7a574f88a1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= false
        v20 .= 0
        for v32 = 1:v21
            let v33 = v1[v32]
                let v34 = v0[v32]
                    v19[v32] <<Finch.initwrite(false)>>= Finch.and(v34,!(v33))
                    v20[] += !isequal(Finch.and(v34,!(v33)),false)
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v15,v16,v17,v18,v19,v20
    end
end)

function kernel_1ac40f55770542d99c8c3f7a574f88a1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_1ac40f55770542d99c8c3f7a574f88a1_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, glam_s_v18, v19, glam_s_v20, v21)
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
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 12
# arguments: #unvisited_stored#2956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2957 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2945 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2958 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_to_sparse#2958, #unvisited_use_dense#2945, G, frontier, level, level_idx, unvisited
# reuses kernel_20625991b96b479fac7ed1a196f6413b

# block kernel 13
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2945 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_use_dense#2945, G, frontier, level, level_idx, unvisited
# reuses kernel_539e8bf814c5424a9634386d949d7406

# block kernel 14
# arguments: #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2945 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_use_dense#2945, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_d540be90f14f447c9fb41c66fbd14284_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v32 = 1:v21
            v0[v32] &= !(v1[v32])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v15,v16,v17,v18,v19,v20
    end
end)

function kernel_d540be90f14f447c9fb41c66fbd14284(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_d540be90f14f447c9fb41c66fbd14284_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21)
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
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 15
# arguments: #unvisited_use_dense#2945 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, #unvisited_use_dense#2945, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_dd55be3e1306463ebe60c900ca5ec357_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v0,v16,v17,v18,v19,v20
    end
end)

function kernel_dd55be3e1306463ebe60c900ca5ec357(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_dd55be3e1306463ebe60c900ca5ec357_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21)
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

# block kernel 16
# arguments: #frontier_stored#2920 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2921 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_size#2924 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2926 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2928 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2929 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #push_pull_condition#2929, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_972a1889caf840fa995fbe9adcb3b738_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v26[] := (max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1))
        v27[] := (max(min(v4[],v3[]),1) * max(min(min(v0[],v5[]),(v6[] / max(max(v0[],v5[]),1))),1))
        v28[] := (v26[] <= v27[])
        return v5,v7,v8,v9,v10,v11,v12,v2,v13,v14,v15,v16,v17,v18,v28,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_972a1889caf840fa995fbe9adcb3b738(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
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
    glam_results = kernel_972a1889caf840fa995fbe9adcb3b738_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, glam_s_v24, v25, glam_s_v26, glam_s_v27, glam_s_v28)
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

# block kernel 17
# arguments: ##frontier_alt#2930_size#2983 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#2984 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2916_alt#2977_size#2982 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_est#2987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_use_dense#2981 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#2981, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_abca85ec536e4815bd3cd17595317fc5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v26,v11,v12,v2,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

function kernel_abca85ec536e4815bd3cd17595317fc5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_results = kernel_abca85ec536e4815bd3cd17595317fc5_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26)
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

# block kernel 18
# arguments: #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2916_alt#2977_nnz_count#2980 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited, ###frontier#2916_alt#2977_nnz_count#2980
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
    Finch.@finch_kernel function kernel_8876e3bba98a43f1b39e017becad67d6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_8876e3bba98a43f1b39e017becad67d6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_8876e3bba98a43f1b39e017becad67d6_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v24)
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

# block kernel 19
# arguments: ###frontier#2916_alt#2977_stored#2988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2916_alt#2977_size#2989 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_use_dense#2981 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2916_to_sparse#2990 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_to_sparse#2990, ##frontier#2916_use_dense#2981, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_1e563d43f35940aaa01f8289dd7b0e70_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := (v0[] > (0.04 * v1[]))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !(v23[])
        return v2,v3,v4,v5,v6,v7,v24,v23,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

function kernel_1e563d43f35940aaa01f8289dd7b0e70(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_1e563d43f35940aaa01f8289dd7b0e70_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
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

# block kernel 20
# arguments: ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_use_dense#2981 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#2981, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_641a2c76933c451d84b3f219e5fe1c8d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

function kernel_641a2c76933c451d84b3f219e5fe1c8d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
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
    glam_results = kernel_641a2c76933c451d84b3f219e5fe1c8d_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22)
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

# block kernel 21
# arguments: #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_use_dense#2981 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#2981, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_c94ef3e1925b44fda4d57489a03c63fd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_c94ef3e1925b44fda4d57489a03c63fd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_c94ef3e1925b44fda4d57489a03c63fd_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v24)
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

# block kernel 22
# arguments: ##frontier#2916_use_dense#2981 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_d9503a73551f4df1884246e3a024f464_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v22,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_d9503a73551f4df1884246e3a024f464(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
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
    glam_results = kernel_d9503a73551f4df1884246e3a024f464_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22)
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

# block kernel 23
# arguments: ##G_T#2919_size#2993 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#2994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2930_size#2995 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2916_alt#2977_size#2992 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_est#2997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_use_dense#2991 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#2991, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_919898c34e1143d3bcd7e241fb465a08_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(min(v2[],v3[]),(v2[] / max(max(v2[],v3[]),1))),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v3,v6,v7,v8,v9,v26,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

function kernel_919898c34e1143d3bcd7e241fb465a08(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_results = kernel_919898c34e1143d3bcd7e241fb465a08_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26)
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

# block kernel 24
# arguments: #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2916_alt#2977_nnz_count#2980 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#4420 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited, ###frontier#2916_alt#2977_nnz_count#2980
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
    Finch.@finch_kernel function kernel_33d66efd2a294d3cb44baef1e96dc6d6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_33d66efd2a294d3cb44baef1e96dc6d6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_33d66efd2a294d3cb44baef1e96dc6d6_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24)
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

# block kernel 25
# arguments: ###frontier#2916_alt#2977_stored#2998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2916_alt#2977_size#2999 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_use_dense#2991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2916_to_sparse#3000 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_to_sparse#3000, ##frontier#2916_use_dense#2991, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_1e563d43f35940aaa01f8289dd7b0e70

# block kernel 26
# arguments: ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_use_dense#2991 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#2991, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_641a2c76933c451d84b3f219e5fe1c8d

# block kernel 27
# arguments: #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_use_dense#2991 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#4480 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#2991, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_fc055e9c596f4dc19d9efff8e44177b3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_fc055e9c596f4dc19d9efff8e44177b3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_fc055e9c596f4dc19d9efff8e44177b3_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, v24)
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

# block kernel 28
# arguments: ##frontier#2916_use_dense#2991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_d9503a73551f4df1884246e3a024f464

# block kernel 29
# arguments: #frontier_stored#2920 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2921 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_size#2924 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2926 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2928 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2929 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #push_pull_condition#2929, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_972a1889caf840fa995fbe9adcb3b738

# block kernel 30
# arguments: ##frontier_alt#2930_size#3003 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#3004 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#2941_stored#3006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2916_alt#2977_size#3002 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_est#3007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_use_dense#3001 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#3001, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_a3f43aa739dc4570a1035060dcb267aa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v26,v11,v12,v13,v2,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

function kernel_a3f43aa739dc4570a1035060dcb267aa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_results = kernel_a3f43aa739dc4570a1035060dcb267aa_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26)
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

# block kernel 31
# arguments: #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2916_alt#2977_nnz_count#2980 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited, ###frontier#2916_alt#2977_nnz_count#2980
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
    Finch.@finch_kernel function kernel_750379282a6d4deb82a1231a1d2995ce_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_750379282a6d4deb82a1231a1d2995ce(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_750379282a6d4deb82a1231a1d2995ce_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v24)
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

# block kernel 32
# arguments: ###frontier#2916_alt#2977_stored#3008 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2916_alt#2977_size#3009 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_use_dense#3001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2916_to_sparse#3010 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_to_sparse#3010, ##frontier#2916_use_dense#3001, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_1e563d43f35940aaa01f8289dd7b0e70

# block kernel 33
# arguments: ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_use_dense#3001 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#3001, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_641a2c76933c451d84b3f219e5fe1c8d

# block kernel 34
# arguments: #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_use_dense#3001 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#3001, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_0799ebeb5db34e91bd3ee7dbc81a2be3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_0799ebeb5db34e91bd3ee7dbc81a2be3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_0799ebeb5db34e91bd3ee7dbc81a2be3_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, v20, v21, v22, v24)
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

# block kernel 35
# arguments: ##frontier#2916_use_dense#3001 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_d9503a73551f4df1884246e3a024f464

# block kernel 36
# arguments: ##G_T#2919_size#3013 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#2941_stored#3014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2930_size#3015 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2916_alt#2977_size#3012 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_est#3017 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_use_dense#3011 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#3011, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_41b9c9fcc5c44d56a8fa63eedc40bc4b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(min(v2[],v3[]),(v2[] / max(max(v2[],v3[]),1))),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v3,v7,v8,v9,v26,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

function kernel_41b9c9fcc5c44d56a8fa63eedc40bc4b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_results = kernel_41b9c9fcc5c44d56a8fa63eedc40bc4b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26)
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

# block kernel 37
# arguments: #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2916_alt#2977_nnz_count#2980 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#5202 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited, ###frontier#2916_alt#2977_nnz_count#2980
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
    Finch.@finch_kernel function kernel_c7fb10d3243645fd8fafc5a0b694b135_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_c7fb10d3243645fd8fafc5a0b694b135(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_c7fb10d3243645fd8fafc5a0b694b135_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v23, v24)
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

# block kernel 38
# arguments: ###frontier#2916_alt#2977_stored#3018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2916_alt#2977_size#3019 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_use_dense#3011 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2916_to_sparse#3020 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_to_sparse#3020, ##frontier#2916_use_dense#3011, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_1e563d43f35940aaa01f8289dd7b0e70

# block kernel 39
# arguments: ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_use_dense#3011 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#3011, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_641a2c76933c451d84b3f219e5fe1c8d

# block kernel 40
# arguments: #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_use_dense#3011 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#5262 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#3011, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_78a62ad3fbe141efaba097f7fcb2ec07_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_78a62ad3fbe141efaba097f7fcb2ec07(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_78a62ad3fbe141efaba097f7fcb2ec07_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, v23, v24)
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

# block kernel 41
# arguments: ##frontier#2916_use_dense#3011 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_d9503a73551f4df1884246e3a024f464

# block kernel 42
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_364f033966b1454eb49fab3c09ace861_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v32 = 1:v21
            v0[v32] |= (v1[v32] * v2[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v1,v0,v2,v20
    end
end)

function kernel_364f033966b1454eb49fab3c09ace861(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_364f033966b1454eb49fab3c09ace861_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, v21)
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
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 43
# arguments: #frontier_size#2961 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#2962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_size#2960 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_negated#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #frontier_negated#2963, #unvisited_alt#2941, #unvisited_size#2960, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_15dfed58fc5446e99da3c34100a84443_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v23[] := (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v23,v16,v17,v18,v19,v20,v21,v22
    end
end)

function kernel_15dfed58fc5446e99da3c34100a84443(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_15dfed58fc5446e99da3c34100a84443_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23)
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

# block kernel 44
# arguments: #unvisited_stored#2964 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_negated#2963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2960 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#2965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2959 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_use_dense#2959, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_e7062a15cad041e69417b07894d508a3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min(min(v0[],max(v1[],1)),v2[])
        v24[] := (v23[] > (0.04 * v2[]))
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v24,v18,v19,v20,v21,v22
    end
end)

function kernel_e7062a15cad041e69417b07894d508a3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_e7062a15cad041e69417b07894d508a3_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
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

# block kernel 45
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_count#2944 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#5671 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2944
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
    Finch.@finch_kernel function kernel_5704515139f344f7a16d0e72ee9f8b14_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= 0
        for v33 = 1:v22
            v21[] += Finch.and(v0[v33],v1[v33])
        end
        v20[] += -(v21[])
        for v34 = 1:v22
            v0[v34] &= !(v1[v34])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v1,v18,v19,v0,v20
    end
end)

function kernel_5704515139f344f7a16d0e72ee9f8b14(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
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
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_5704515139f344f7a16d0e72ee9f8b14_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v18, glam_s_v19, glam_s_v20, glam_s_v21, v22)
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
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 46
# arguments: #unvisited_stored#2966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2967 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2959 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2968 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_to_sparse#2968, #unvisited_use_dense#2959, G, frontier, level, level_idx, unvisited
# reuses kernel_20625991b96b479fac7ed1a196f6413b

# block kernel 47
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2959 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_use_dense#2959, G, frontier, level, level_idx, unvisited
# reuses kernel_539e8bf814c5424a9634386d949d7406

# block kernel 48
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2959 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_use_dense#2959, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_ff8c8a72a9e34aabaf425c7b98bf5e7f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

function kernel_ff8c8a72a9e34aabaf425c7b98bf5e7f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_ff8c8a72a9e34aabaf425c7b98bf5e7f_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, v21)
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
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 49
# arguments: #frontier_size#2961 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#2962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_size#2969 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_negated#2970 :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #frontier_negated#2970, #unvisited_alt#2941, #unvisited_size#2969, G, frontier, level, level_idx, unvisited
# reuses kernel_15dfed58fc5446e99da3c34100a84443

# block kernel 50
# arguments: ##unvisited_alt#2941_stored#2971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_negated#2970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2969 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#2972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2959 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_use_dense#2959, G, frontier, level, level_idx, unvisited
# reuses kernel_e7062a15cad041e69417b07894d508a3

# block kernel 51
# arguments: #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#2944 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2944
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
    Finch.@finch_kernel function kernel_5a5da4d4a7954a0e9b8a43b4ab2ec8ec_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= false
        v20 .= 0
        for v32 = 1:v21
            let v33 = v1[v32]
                let v34 = v0[v32]
                    v19[v32] <<Finch.initwrite(false)>>= Finch.and(v34,!(v33))
                    v20[] += !isequal(Finch.and(v34,!(v33)),false)
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v1,v17,v18,v19,v20
    end
end)

function kernel_5a5da4d4a7954a0e9b8a43b4ab2ec8ec(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_5a5da4d4a7954a0e9b8a43b4ab2ec8ec_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, glam_s_v18, v19, glam_s_v20, v21)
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
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 52
# arguments: #unvisited_stored#2973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#2974 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2959 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2975 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_to_sparse#2975, #unvisited_use_dense#2959, G, frontier, level, level_idx, unvisited
# reuses kernel_20625991b96b479fac7ed1a196f6413b

# block kernel 53
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2959 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_use_dense#2959, G, frontier, level, level_idx, unvisited
# reuses kernel_539e8bf814c5424a9634386d949d7406

# block kernel 54
# arguments: #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2959 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_use_dense#2959, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_f1142e9f6ac247388669f30286bf4f17_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v32 = 1:v21
            v0[v32] &= !(v1[v32])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v1,v18,v19,v20
    end
end)

function kernel_f1142e9f6ac247388669f30286bf4f17(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_f1142e9f6ac247388669f30286bf4f17_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, v21)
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
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 55
# arguments: #unvisited_use_dense#2959 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, #unvisited_use_dense#2959, G, frontier, level, level_idx, unvisited
# reuses kernel_dd55be3e1306463ebe60c900ca5ec357

# block kernel 56
# arguments: #frontier_stored#2920 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2921 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_size#2924 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2926 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2928 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2929 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #push_pull_condition#2929, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_972a1889caf840fa995fbe9adcb3b738

# block kernel 57
# arguments: #frontier_stored#3023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#3024 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#3026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2916_alt#2977_size#3022 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_est#3027 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_use_dense#3021 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#3021, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_92d8dacd9eb0429c8f3d9e12917c83d2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v26,v11,v12,v13,v14,v2,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

function kernel_92d8dacd9eb0429c8f3d9e12917c83d2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_results = kernel_92d8dacd9eb0429c8f3d9e12917c83d2_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26)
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

# block kernel 58
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2916_alt#2977_nnz_count#2980 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited, ###frontier#2916_alt#2977_nnz_count#2980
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
    Finch.@finch_kernel function kernel_adc201b874f14bb9ba7ef61cc43fcfbc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_adc201b874f14bb9ba7ef61cc43fcfbc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_adc201b874f14bb9ba7ef61cc43fcfbc_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, glam_s_v19, v20, glam_s_v21, v22, v24)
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

# block kernel 59
# arguments: ###frontier#2916_alt#2977_stored#3028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2916_alt#2977_size#3029 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_use_dense#3021 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2916_to_sparse#3030 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_to_sparse#3030, ##frontier#2916_use_dense#3021, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_1e563d43f35940aaa01f8289dd7b0e70

# block kernel 60
# arguments: ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_use_dense#3021 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#3021, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_641a2c76933c451d84b3f219e5fe1c8d

# block kernel 61
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_use_dense#3021 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#3021, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_5dbb8e84ff4241e5be379c406339b7b5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_5dbb8e84ff4241e5be379c406339b7b5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_5dbb8e84ff4241e5be379c406339b7b5_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, glam_s_v20, v21, v22, v24)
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

# block kernel 62
# arguments: ##frontier#2916_use_dense#3021 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_d9503a73551f4df1884246e3a024f464

# block kernel 63
# arguments: ##G_T#2919_size#3033 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#3034 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#3035 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#3037 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#2916_alt#2977_size#3032 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_est#3038 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_use_dense#3031 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#3031, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_e8546bc627ae4d749fe7f3c0a6639d10_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min((max(min(v0[],v1[]),1) * max(min(min(v2[],v3[]),(v4[] / max(max(v2[],v3[]),1))),1)),v5[])
        v27[] := (v26[] > (0.04 * v5[]))
        return v6,v7,v8,v3,v9,v10,v27,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_e8546bc627ae4d749fe7f3c0a6639d10(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_e8546bc627ae4d749fe7f3c0a6639d10_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, glam_s_v24, v25, glam_s_v26, glam_s_v27)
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

# block kernel 64
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2916_alt#2977_nnz_count#2980 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#6727 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited, ###frontier#2916_alt#2977_nnz_count#2980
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
    Finch.@finch_kernel function kernel_bb4a6e69809d4df8b52d66fd1e8268a1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_bb4a6e69809d4df8b52d66fd1e8268a1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_bb4a6e69809d4df8b52d66fd1e8268a1_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24)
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

# block kernel 65
# arguments: ###frontier#2916_alt#2977_stored#3039 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2916_alt#2977_size#3040 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_use_dense#3031 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2916_to_sparse#3041 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_to_sparse#3041, ##frontier#2916_use_dense#3031, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_1e563d43f35940aaa01f8289dd7b0e70

# block kernel 66
# arguments: ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_use_dense#3031 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#3031, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_641a2c76933c451d84b3f219e5fe1c8d

# block kernel 67
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_use_dense#3031 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#6787 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#3031, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_08d1c3bdd12b4b57a52aa460c2de4604_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_08d1c3bdd12b4b57a52aa460c2de4604(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_08d1c3bdd12b4b57a52aa460c2de4604_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23, v24)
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

# block kernel 68
# arguments: ##frontier#2916_use_dense#3031 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_d9503a73551f4df1884246e3a024f464

# block kernel 69
# arguments: #frontier_stored#2920 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#2921 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_size#2924 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#2926 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2928 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2929 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #push_pull_condition#2929, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_972a1889caf840fa995fbe9adcb3b738

# block kernel 70
# arguments: #frontier_stored#3044 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#3045 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#2941_stored#3047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2916_alt#2977_size#3043 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_est#3048 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_use_dense#3042 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#3042, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_e8b5d77e7b2e454a9f890514c60167ef_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v26[] := (v25[] > (0.04 * v4[]))
        return v5,v6,v7,v8,v9,v10,v26,v11,v12,v13,v14,v15,v2,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

function kernel_e8b5d77e7b2e454a9f890514c60167ef(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_results = kernel_e8b5d77e7b2e454a9f890514c60167ef_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26)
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

# block kernel 71
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2916_alt#2977_nnz_count#2980 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited, ###frontier#2916_alt#2977_nnz_count#2980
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
    Finch.@finch_kernel function kernel_47b5c6633731420a8865b990548e1bfc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_47b5c6633731420a8865b990548e1bfc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_47b5c6633731420a8865b990548e1bfc_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v24)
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

# block kernel 72
# arguments: ###frontier#2916_alt#2977_stored#3049 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2916_alt#2977_size#3050 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_use_dense#3042 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2916_to_sparse#3051 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_to_sparse#3051, ##frontier#2916_use_dense#3042, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_1e563d43f35940aaa01f8289dd7b0e70

# block kernel 73
# arguments: ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_use_dense#3042 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#3042, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_641a2c76933c451d84b3f219e5fe1c8d

# block kernel 74
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_use_dense#3042 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#3042, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_a19c297e7bf84f988d6f7a9d0cad323d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_a19c297e7bf84f988d6f7a9d0cad323d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_a19c297e7bf84f988d6f7a9d0cad323d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, glam_s_v19, v20, v21, v22, v24)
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

# block kernel 75
# arguments: ##frontier#2916_use_dense#3042 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_d9503a73551f4df1884246e3a024f464

# block kernel 76
# arguments: ##G_T#2919_size#3054 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#2941_stored#3055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#3056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#3058 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#2916_alt#2977_size#3053 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_est#3059 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_use_dense#3052 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#3052, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_31f5b493a05d4dfcb5d367f6b6ec9161_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min((max(min(v0[],v1[]),1) * max(min(min(v2[],v3[]),(v4[] / max(max(v2[],v3[]),1))),1)),v5[])
        v27[] := (v26[] > (0.04 * v5[]))
        return v6,v7,v8,v9,v3,v10,v27,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_31f5b493a05d4dfcb5d367f6b6ec9161(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_31f5b493a05d4dfcb5d367f6b6ec9161_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, glam_s_v24, v25, glam_s_v26, glam_s_v27)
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

# block kernel 77
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2916_alt#2977_nnz_count#2980 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#7511 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited, ###frontier#2916_alt#2977_nnz_count#2980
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
    Finch.@finch_kernel function kernel_d4d7d767631b45bbb65d75b789ab71c5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_d4d7d767631b45bbb65d75b789ab71c5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_d4d7d767631b45bbb65d75b789ab71c5_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v23, v24)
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

# block kernel 78
# arguments: ###frontier#2916_alt#2977_stored#3060 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#2916_alt#2977_size#3061 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_use_dense#3052 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2916_to_sparse#3062 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_to_sparse#3062, ##frontier#2916_use_dense#3052, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_1e563d43f35940aaa01f8289dd7b0e70

# block kernel 79
# arguments: ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_use_dense#3052 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#3052, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_641a2c76933c451d84b3f219e5fe1c8d

# block kernel 80
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_use_dense#3052 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#7571 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_use_dense#3052, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_9e3876daa38747578bc6ac6bf21d440e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_9e3876daa38747578bc6ac6bf21d440e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_9e3876daa38747578bc6ac6bf21d440e_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, v21, v22, v23, v24)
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

# block kernel 81
# arguments: ##frontier#2916_use_dense#3052 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_d9503a73551f4df1884246e3a024f464

# block kernel 82
# arguments: ##frontier#2916_stored#2936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2930_size#2935 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#2934 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #frontier_use_dense#2934, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_c03480e61923456387f8d4e0dd2484d3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := min(max(v0[],1),v1[])
        v25[] := (v24[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v25,v17,v18,v19,v20,v21,v22,v23
    end
end)

function kernel_c03480e61923456387f8d4e0dd2484d3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25)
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
    glam_results = kernel_c03480e61923456387f8d4e0dd2484d3_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24, glam_s_v25)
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
# arguments: ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#2930_nnz_count#2933 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited, ##frontier_alt#2930_nnz_count#2933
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
    Finch.@finch_kernel function kernel_f65cc91fe9d04494b37c8570177820dc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

function kernel_f65cc91fe9d04494b37c8570177820dc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_f65cc91fe9d04494b37c8570177820dc_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, glam_s_v22, v23)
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

# block kernel 84
# arguments: ##frontier_alt#2930_stored#2938 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2930_size#2939 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2934 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#2940 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #frontier_to_sparse#2940, #frontier_use_dense#2934, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_c3eb96674c9d4778a0300891ca15bdd1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := (v0[] > (0.04 * v1[]))
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= !(v24[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v25,v24,v17,v18,v19,v20,v21,v22,v23
    end
end)

function kernel_c3eb96674c9d4778a0300891ca15bdd1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25)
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
    glam_results = kernel_c3eb96674c9d4778a0300891ca15bdd1_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24, glam_s_v25)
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

# block kernel 85
# arguments: ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2934 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #frontier_use_dense#2934, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_b5a16423a87e4538a94d304960365d60_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

function kernel_b5a16423a87e4538a94d304960365d60(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_b5a16423a87e4538a94d304960365d60_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23)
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

# block kernel 86
# arguments: ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2934 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #frontier_use_dense#2934, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_b5a16423a87e4538a94d304960365d60

# block kernel 87
# arguments: ##frontier#2916_stored#2936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2930_size#2935 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#2937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#2934 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #frontier_use_dense#2934, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_c03480e61923456387f8d4e0dd2484d3

# block kernel 88
# arguments: #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#2930_nnz_count#2933 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited, ##frontier_alt#2930_nnz_count#2933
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
    Finch.@finch_kernel function kernel_828a4f4c5c5947bf9f6b7e990373e67a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

function kernel_828a4f4c5c5947bf9f6b7e990373e67a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_828a4f4c5c5947bf9f6b7e990373e67a_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, glam_s_v22, v23)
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

# block kernel 89
# arguments: ##frontier_alt#2930_stored#2938 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#2930_size#2939 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2934 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#2940 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #frontier_to_sparse#2940, #frontier_use_dense#2934, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
# reuses kernel_c3eb96674c9d4778a0300891ca15bdd1

# block kernel 90
# arguments: #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2934 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #frontier_use_dense#2934, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_9ae91958429c4f0f9a87bec278e79cd2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

function kernel_9ae91958429c4f0f9a87bec278e79cd2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_9ae91958429c4f0f9a87bec278e79cd2_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23)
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

# block kernel 91
# arguments: #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2934 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #frontier_use_dense#2934, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_d762dca420664dfa91d5c0f713ee8528_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

function kernel_d762dca420664dfa91d5c0f713ee8528(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_d762dca420664dfa91d5c0f713ee8528_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23)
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

# block kernel 92
# arguments: #frontier_use_dense#2934 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2932 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #frontier_in_dense#2932, #frontier_use_dense#2934, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_a62d21c11cec49cab2eeba31bf142122_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v23,v0,v17,v18,v19,v20,v21,v1,v22
    end
end)

function kernel_a62d21c11cec49cab2eeba31bf142122(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_a62d21c11cec49cab2eeba31bf142122_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, v21, v22, glam_s_v23)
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

# block kernel 93
# arguments: ##frontier_alt#2930_stored#3063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2932 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #frontier_in_dense#2932, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_2448b9afa3ea418c8399cc818b022ae6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= (v0[] > 0.0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24,v23
    end
end)

function kernel_2448b9afa3ea418c8399cc818b022ae6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_2448b9afa3ea418c8399cc818b022ae6_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24)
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

# block kernel 94
# arguments: #frontier_stored#3064 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#2996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2919_stored#3057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2916_alt#2977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2919 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#3046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2916 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2932 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2941 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2919_stored#2925, ##G_T#2919_stored#2996, ##G_T#2919_stored#3016, ##G_T#2919_stored#3036, ##G_T#2919_stored#3057, ##frontier#2916_alt#2977, ##frontier#2916_in_dense#2979, #G_T#2919, #G_stored#2922, #G_stored#2985, #G_stored#3005, #G_stored#3025, #G_stored#3046, #frontier#2916, #frontier_alt#2930, #frontier_in_dense#2932, #unvisited_alt#2941, #unvisited_in_dense#2943, G, frontier, level, level_idx, nonempty, unvisited
# reuses kernel_2448b9afa3ea418c8399cc818b022ae6

# block kernel 95
# arguments: #unvisited_in_dense#2943 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2916_in_dense#2979 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_alt#2976 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#2916_in_dense#2979, #unvisited_in_alt#2976, level
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a5c12d29e2e946a39e2771328306dfda_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_a5c12d29e2e946a39e2771328306dfda(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_a5c12d29e2e946a39e2771328306dfda_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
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
    local nG0, frontier, level, unvisited, _unvisited_nnz_count_2944, level_idx, nonempty, _init_arg_2917, _frontier_2916, _G_T_2919, _G_stored_2922, __G_T_2919_stored_2925, _init_arg_2931, _frontier_alt_2930, __frontier_alt_2930_nnz_count_2933, _frontier_in_dense_2932, _init_arg_2942, _unvisited_alt_2941, _unvisited_in_dense_2943, _init_arg_2978, __frontier_2916_alt_2977, ___frontier_2916_alt_2977_nnz_count_2980, __frontier_2916_in_dense_2979, _G_stored_2985, __G_T_2919_stored_2996, _G_stored_3005, __G_T_2919_stored_3016, _G_stored_3025, __G_T_2919_stored_3036, _G_stored_3046, __G_T_2919_stored_3057, __frontier_alt_2930_size_2947, _unvisited_size_2946, _unvisited_stored_2948, _unvisited_est_2949, _unvisited_use_dense_2945, _unvisited_nnz_delta_3425, _unvisited_stored_2950, _unvisited_size_2951, _unvisited_to_sparse_2952, _unvisited_size_2953, __unvisited_alt_2941_stored_2954, _unvisited_est_2955, _unvisited_stored_2956, _unvisited_size_2957, _unvisited_to_sparse_2958, _frontier_stored_2920, _G_size_2921, _unvisited_stored_2923, __G_T_2919_size_2924, _frontier_size_2926, _push_pull_cost_2927, _push_pull_cost_2928, _push_pull_condition_2929, ___frontier_2916_alt_2977_size_2982, __frontier_alt_2930_size_2983, _G_size_2984, _unvisited_stored_2986, __frontier_2916_est_2987, __frontier_2916_use_dense_2981, ___frontier_2916_alt_2977_stored_2988, ___frontier_2916_alt_2977_size_2989, __frontier_2916_to_sparse_2990, ___frontier_2916_alt_2977_size_2992, __G_T_2919_size_2993, _unvisited_stored_2994, __frontier_alt_2930_size_2995, __frontier_2916_est_2997, __frontier_2916_use_dense_2991, _short_circuit_4420, ___frontier_2916_alt_2977_stored_2998, ___frontier_2916_alt_2977_size_2999, __frontier_2916_to_sparse_3000, _short_circuit_4480, ___frontier_2916_alt_2977_size_3002, __frontier_alt_2930_size_3003, _G_size_3004, __unvisited_alt_2941_stored_3006, __frontier_2916_est_3007, __frontier_2916_use_dense_3001, ___frontier_2916_alt_2977_stored_3008, ___frontier_2916_alt_2977_size_3009, __frontier_2916_to_sparse_3010, ___frontier_2916_alt_2977_size_3012, __G_T_2919_size_3013, __unvisited_alt_2941_stored_3014, __frontier_alt_2930_size_3015, __frontier_2916_est_3017, __frontier_2916_use_dense_3011, _short_circuit_5202, ___frontier_2916_alt_2977_stored_3018, ___frontier_2916_alt_2977_size_3019, __frontier_2916_to_sparse_3020, _short_circuit_5262, _frontier_size_2961, _frontier_stored_2962, _unvisited_size_2960, _frontier_negated_2963, _unvisited_stored_2964, _unvisited_est_2965, _unvisited_use_dense_2959, _unvisited_nnz_delta_5671, _unvisited_stored_2966, _unvisited_size_2967, _unvisited_to_sparse_2968, _unvisited_size_2969, _frontier_negated_2970, __unvisited_alt_2941_stored_2971, _unvisited_est_2972, _unvisited_stored_2973, _unvisited_size_2974, _unvisited_to_sparse_2975, ___frontier_2916_alt_2977_size_3022, _frontier_stored_3023, _G_size_3024, _unvisited_stored_3026, __frontier_2916_est_3027, __frontier_2916_use_dense_3021, ___frontier_2916_alt_2977_stored_3028, ___frontier_2916_alt_2977_size_3029, __frontier_2916_to_sparse_3030, ___frontier_2916_alt_2977_size_3032, __G_T_2919_size_3033, _unvisited_stored_3034, _frontier_stored_3035, _frontier_size_3037, __frontier_2916_est_3038, __frontier_2916_use_dense_3031, _short_circuit_6727, ___frontier_2916_alt_2977_stored_3039, ___frontier_2916_alt_2977_size_3040, __frontier_2916_to_sparse_3041, _short_circuit_6787, ___frontier_2916_alt_2977_size_3043, _frontier_stored_3044, _G_size_3045, __unvisited_alt_2941_stored_3047, __frontier_2916_est_3048, __frontier_2916_use_dense_3042, ___frontier_2916_alt_2977_stored_3049, ___frontier_2916_alt_2977_size_3050, __frontier_2916_to_sparse_3051, ___frontier_2916_alt_2977_size_3053, __G_T_2919_size_3054, __unvisited_alt_2941_stored_3055, _frontier_stored_3056, _frontier_size_3058, __frontier_2916_est_3059, __frontier_2916_use_dense_3052, _short_circuit_7511, ___frontier_2916_alt_2977_stored_3060, ___frontier_2916_alt_2977_size_3061, __frontier_2916_to_sparse_3062, _short_circuit_7571, __frontier_alt_2930_size_2935, __frontier_2916_stored_2936, _frontier_est_2937, _frontier_use_dense_2934, __frontier_alt_2930_stored_2938, __frontier_alt_2930_size_2939, _frontier_to_sparse_2940, __frontier_alt_2930_stored_3063, _frontier_stored_3064, _unvisited_in_alt_2976
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(nG0[])), Finch.PlusOneVector(Int64[])))
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(nG0[]))), Int(nG0[])))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _unvisited_nnz_count_2944 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_2944 = glam_release!(_unvisited_nnz_count_2944, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _unvisited_nnz_count_2944 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_2944, ) = kernel_fa6a7b274ff04d0ea7e5ba8d670e7d66(frontier, source, unvisited, G, level, level_idx, nonempty, _unvisited_nnz_count_2944, finch_size(unvisited, 0))
    _init_arg_2917 = glam_size(frontier, 0)
    _frontier_2916 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2917[]))), Int(_init_arg_2917[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2917[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2917 = glam_release!(_init_arg_2917, glam_args)
    _G_T_2919 = glam_transpose(G, (1, 0,))
    _G_stored_2922 = glam_dimension_size(G, 1)
    __G_T_2919_stored_2925 = glam_dimension_size(_G_T_2919, 1)
    _init_arg_2931 = glam_size(frontier, 0)
    _frontier_alt_2930 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2931[]))), Int(_init_arg_2931[])))
    _init_arg_2931 = glam_release!(_init_arg_2931, glam_args)
    __frontier_alt_2930_nnz_count_2933 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_2932 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_2919_stored_2925, _G_T_2919, _G_stored_2922, _frontier_2916, _frontier_alt_2930, _frontier_in_dense_2932, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_40a26d17bbf24f1fa0d0243d90c11ffe(__G_T_2919_stored_2925, _G_T_2919, _G_stored_2922, _frontier_2916, _frontier_alt_2930, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_2932)
    _init_arg_2942 = glam_size(unvisited, 0)
    _unvisited_alt_2941 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2942[]))), Int(_init_arg_2942[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2942[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2942 = glam_release!(_init_arg_2942, glam_args)
    _unvisited_in_dense_2943 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_2919_stored_2925, _G_T_2919, _G_stored_2922, _frontier_2916, _frontier_alt_2930, _frontier_in_dense_2932, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_297e9c01c3b0439f9cc2c1a5315bb559(__G_T_2919_stored_2925, _G_T_2919, _G_stored_2922, _frontier_2916, _frontier_alt_2930, _frontier_in_dense_2932, _unvisited_alt_2941, G, frontier, level, level_idx, nonempty, unvisited, _unvisited_in_dense_2943)
    _init_arg_2978 = glam_size(_frontier_2916, 0)
    __frontier_2916_alt_2977 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2978[]))), Int(_init_arg_2978[])))
    _init_arg_2978 = glam_release!(_init_arg_2978, glam_args)
    ___frontier_2916_alt_2977_nnz_count_2980 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_2916_in_dense_2979 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_2919_stored_2925, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _frontier_2916, _frontier_alt_2930, _frontier_in_dense_2932, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_3db8b3287ea645b7b70e84601efc9db2(__G_T_2919_stored_2925, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _frontier_2916, _frontier_alt_2930, _frontier_in_dense_2932, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, nonempty, unvisited, __frontier_2916_in_dense_2979)
    _G_stored_2985 = glam_dimension_size(G, 1)
    __G_T_2919_stored_2996 = glam_dimension_size(_G_T_2919, 1)
    _G_stored_3005 = glam_dimension_size(G, 1)
    __G_T_2919_stored_3016 = glam_dimension_size(_G_T_2919, 1)
    _G_stored_3025 = glam_dimension_size(G, 1)
    __G_T_2919_stored_3036 = glam_dimension_size(_G_T_2919, 1)
    _G_stored_3046 = glam_dimension_size(G, 1)
    __G_T_2919_stored_3057 = glam_dimension_size(_G_T_2919, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_2916_in_dense_2979 = glam_release!(__frontier_2916_in_dense_2979, glam_args)
        if _frontier_in_dense_2932[]
            _frontier_in_dense_2932 = glam_release!(_frontier_in_dense_2932, glam_args)
            (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_a55af95603d64ca7982bb7421cb90400(level, _frontier_alt_2930, level_idx, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, unvisited, finch_size(level, 0))
            __frontier_alt_2930_size_2947 = glam_size(_frontier_alt_2930, 0)
            if _unvisited_in_dense_2943[]
                _unvisited_in_dense_2943 = glam_release!(_unvisited_in_dense_2943, glam_args)
                _unvisited_size_2946 = glam_size(unvisited, 0)
                _unvisited_stored_2948 = glam_nnz(unvisited, _unvisited_nnz_count_2944, 0)
                _unvisited_est_2949 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2945 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_use_dense_2945, G, frontier, level, level_idx, unvisited, ) = kernel_688212701cf94a34ae10b3618d48a773(_unvisited_stored_2948, __frontier_alt_2930_size_2947, _unvisited_size_2946, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, G, frontier, level, level_idx, unvisited, _unvisited_est_2949, _unvisited_use_dense_2945)
                __frontier_alt_2930_size_2947 = glam_release!(__frontier_alt_2930_size_2947, glam_args)
                _unvisited_est_2949 = glam_release!(_unvisited_est_2949, glam_args)
                _unvisited_size_2946 = glam_release!(_unvisited_size_2946, glam_args)
                _unvisited_stored_2948 = glam_release!(_unvisited_stored_2948, glam_args)
                if _unvisited_use_dense_2945[]
                    _unvisited_nnz_delta_3425 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2944, ) = kernel_68ce9b29c7d4417c86c09997a5efa25c(unvisited, _frontier_alt_2930, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _unvisited_alt_2941, G, frontier, level, level_idx, _unvisited_nnz_count_2944, _unvisited_nnz_delta_3425, finch_size(unvisited, 0))
                    _unvisited_nnz_delta_3425 = glam_release!(_unvisited_nnz_delta_3425, glam_args)
                    _unvisited_use_dense_2945 = glam_release!(_unvisited_use_dense_2945, glam_args)
                    _unvisited_stored_2950 = glam_nnz(unvisited, _unvisited_nnz_count_2944, 0)
                    _unvisited_size_2951 = glam_size(unvisited, 0)
                    _unvisited_use_dense_2945 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2952 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_to_sparse_2952, _unvisited_use_dense_2945, G, frontier, level, level_idx, unvisited, ) = kernel_20625991b96b479fac7ed1a196f6413b(_unvisited_stored_2950, _unvisited_size_2951, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_2945, _unvisited_to_sparse_2952)
                    _unvisited_size_2951 = glam_release!(_unvisited_size_2951, glam_args)
                    _unvisited_stored_2950 = glam_release!(_unvisited_stored_2950, glam_args)
                    if _unvisited_to_sparse_2952[]
                        _unvisited_to_sparse_2952 = glam_release!(_unvisited_to_sparse_2952, glam_args)
                        _unvisited_alt_2941 = glam_release!(_unvisited_alt_2941, glam_args)
                        _unvisited_alt_2941 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_use_dense_2945, G, frontier, level, level_idx, unvisited, ) = kernel_539e8bf814c5424a9634386d949d7406(unvisited, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_use_dense_2945, G, frontier, level, level_idx, _unvisited_alt_2941, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2952 = glam_release!(_unvisited_to_sparse_2952, glam_args)
                    end
                else
                    _unvisited_alt_2941 = glam_release!(_unvisited_alt_2941, glam_args)
                    _unvisited_alt_2941 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_use_dense_2945, G, frontier, level, level_idx, unvisited, ) = kernel_cf4068316b9e413b929ee3068f96d87f(unvisited, _frontier_alt_2930, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _unvisited_use_dense_2945, G, frontier, level, level_idx, _unvisited_alt_2941, finch_size(unvisited, 0))
                end
            else
                _unvisited_in_dense_2943 = glam_release!(_unvisited_in_dense_2943, glam_args)
                _unvisited_size_2953 = glam_size(unvisited, 0)
                __unvisited_alt_2941_stored_2954 = glam_dimension_size(_unvisited_alt_2941, 0)
                _unvisited_est_2955 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2945 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_use_dense_2945, G, frontier, level, level_idx, unvisited, ) = kernel_688212701cf94a34ae10b3618d48a773(__unvisited_alt_2941_stored_2954, __frontier_alt_2930_size_2947, _unvisited_size_2953, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, G, frontier, level, level_idx, unvisited, _unvisited_est_2955, _unvisited_use_dense_2945)
                __frontier_alt_2930_size_2947 = glam_release!(__frontier_alt_2930_size_2947, glam_args)
                __unvisited_alt_2941_stored_2954 = glam_release!(__unvisited_alt_2941_stored_2954, glam_args)
                _unvisited_est_2955 = glam_release!(_unvisited_est_2955, glam_args)
                _unvisited_size_2953 = glam_release!(_unvisited_size_2953, glam_args)
                if _unvisited_use_dense_2945[]
                    _unvisited_nnz_count_2944 = glam_release!(_unvisited_nnz_count_2944, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_unvisited_alt_2941, 0), ))
                    _unvisited_nnz_count_2944 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2944, ) = kernel_1ac40f55770542d99c8c3f7a574f88a1(_unvisited_alt_2941, _frontier_alt_2930, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2944, finch_size(_unvisited_alt_2941, 0))
                    _unvisited_use_dense_2945 = glam_release!(_unvisited_use_dense_2945, glam_args)
                    _unvisited_stored_2956 = glam_nnz(unvisited, _unvisited_nnz_count_2944, 0)
                    _unvisited_size_2957 = glam_size(unvisited, 0)
                    _unvisited_use_dense_2945 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2958 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_to_sparse_2958, _unvisited_use_dense_2945, G, frontier, level, level_idx, unvisited, ) = kernel_20625991b96b479fac7ed1a196f6413b(_unvisited_stored_2956, _unvisited_size_2957, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_2945, _unvisited_to_sparse_2958)
                    _unvisited_size_2957 = glam_release!(_unvisited_size_2957, glam_args)
                    _unvisited_stored_2956 = glam_release!(_unvisited_stored_2956, glam_args)
                    if _unvisited_to_sparse_2958[]
                        _unvisited_to_sparse_2958 = glam_release!(_unvisited_to_sparse_2958, glam_args)
                        _unvisited_alt_2941 = glam_release!(_unvisited_alt_2941, glam_args)
                        _unvisited_alt_2941 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_use_dense_2945, G, frontier, level, level_idx, unvisited, ) = kernel_539e8bf814c5424a9634386d949d7406(unvisited, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_use_dense_2945, G, frontier, level, level_idx, _unvisited_alt_2941, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2958 = glam_release!(_unvisited_to_sparse_2958, glam_args)
                    end
                else
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_use_dense_2945, G, frontier, level, level_idx, unvisited, ) = kernel_d540be90f14f447c9fb41c66fbd14284(_unvisited_alt_2941, _frontier_alt_2930, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _unvisited_use_dense_2945, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_2941, 0))
                end
            end
            _unvisited_in_dense_2943 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, _unvisited_use_dense_2945, G, frontier, level, level_idx, unvisited, ) = kernel_dd55be3e1306463ebe60c900ca5ec357(_unvisited_use_dense_2945, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_2943)
            _frontier_stored_2920 = glam_nnz(_frontier_alt_2930, __frontier_alt_2930_nnz_count_2933, 0)
            _G_size_2921 = glam_size(G, 0)
            if _unvisited_use_dense_2945[]
                _unvisited_use_dense_2945 = glam_release!(_unvisited_use_dense_2945, glam_args)
                _unvisited_stored_2923 = glam_nnz(unvisited, _unvisited_nnz_count_2944, 0)
                __G_T_2919_size_2924 = glam_size(_G_T_2919, 0)
                _frontier_size_2926 = glam_size(_frontier_alt_2930, 0)
                _push_pull_cost_2927 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2928 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2929 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _push_pull_condition_2929, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_972a1889caf840fa995fbe9adcb3b738(_frontier_stored_2920, _G_size_2921, _G_stored_2922, _unvisited_stored_2923, __G_T_2919_size_2924, __G_T_2919_stored_2925, _frontier_size_2926, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _push_pull_cost_2927, _push_pull_cost_2928, _push_pull_condition_2929)
                __G_T_2919_size_2924 = glam_release!(__G_T_2919_size_2924, glam_args)
                _G_size_2921 = glam_release!(_G_size_2921, glam_args)
                _frontier_size_2926 = glam_release!(_frontier_size_2926, glam_args)
                _frontier_stored_2920 = glam_release!(_frontier_stored_2920, glam_args)
                _push_pull_cost_2927 = glam_release!(_push_pull_cost_2927, glam_args)
                _push_pull_cost_2928 = glam_release!(_push_pull_cost_2928, glam_args)
                _unvisited_stored_2923 = glam_release!(_unvisited_stored_2923, glam_args)
                if _push_pull_condition_2929[]
                    _push_pull_condition_2929 = glam_release!(_push_pull_condition_2929, glam_args)
                    ___frontier_2916_alt_2977_size_2982 = glam_size(__frontier_2916_alt_2977, 0)
                    __frontier_alt_2930_size_2983 = glam_size(_frontier_alt_2930, 0)
                    _G_size_2984 = glam_size(G, 0)
                    _unvisited_stored_2986 = glam_nnz(unvisited, _unvisited_nnz_count_2944, 0)
                    __frontier_2916_est_2987 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2916_use_dense_2981 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_2981, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_abca85ec536e4815bd3cd17595317fc5(__frontier_alt_2930_size_2983, _G_size_2984, _G_stored_2985, _unvisited_stored_2986, ___frontier_2916_alt_2977_size_2982, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_est_2987, __frontier_2916_use_dense_2981)
                    ___frontier_2916_alt_2977_size_2982 = glam_release!(___frontier_2916_alt_2977_size_2982, glam_args)
                    __frontier_2916_est_2987 = glam_release!(__frontier_2916_est_2987, glam_args)
                    __frontier_alt_2930_size_2983 = glam_release!(__frontier_alt_2930_size_2983, glam_args)
                    _G_size_2984 = glam_release!(_G_size_2984, glam_args)
                    _unvisited_stored_2986 = glam_release!(_unvisited_stored_2986, glam_args)
                    if __frontier_2916_use_dense_2981[]
                        ___frontier_2916_alt_2977_nnz_count_2980 = glam_release!(___frontier_2916_alt_2977_nnz_count_2980, glam_args)
                        __frontier_2916_alt_2977 = glam_release!(__frontier_2916_alt_2977, glam_args)
                        __frontier_2916_alt_2977 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2916_alt_2977_nnz_count_2980 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ___frontier_2916_alt_2977_nnz_count_2980, ) = kernel_8876e3bba98a43f1b39e017becad67d6(_frontier_alt_2930, G, unvisited, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _unvisited_alt_2941, _unvisited_in_dense_2943, frontier, level, level_idx, __frontier_2916_alt_2977, ___frontier_2916_alt_2977_nnz_count_2980, finch_size(_frontier_alt_2930, 0), finch_size(G, 1))
                        __frontier_2916_use_dense_2981 = glam_release!(__frontier_2916_use_dense_2981, glam_args)
                        ___frontier_2916_alt_2977_stored_2988 = glam_nnz(__frontier_2916_alt_2977, ___frontier_2916_alt_2977_nnz_count_2980, 0)
                        ___frontier_2916_alt_2977_size_2989 = glam_size(__frontier_2916_alt_2977, 0)
                        __frontier_2916_use_dense_2981 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2916_to_sparse_2990 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_to_sparse_2990, __frontier_2916_use_dense_2981, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_1e563d43f35940aaa01f8289dd7b0e70(___frontier_2916_alt_2977_stored_2988, ___frontier_2916_alt_2977_size_2989, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_use_dense_2981, __frontier_2916_to_sparse_2990)
                        ___frontier_2916_alt_2977_size_2989 = glam_release!(___frontier_2916_alt_2977_size_2989, glam_args)
                        ___frontier_2916_alt_2977_stored_2988 = glam_release!(___frontier_2916_alt_2977_stored_2988, glam_args)
                        if __frontier_2916_to_sparse_2990[]
                            __frontier_2916_to_sparse_2990 = glam_release!(__frontier_2916_to_sparse_2990, glam_args)
                            _frontier_2916 = glam_release!(_frontier_2916, glam_args)
                            _frontier_2916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2916_alt_2977, 0), ))
                            (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_2981, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_641a2c76933c451d84b3f219e5fe1c8d(__frontier_2916_alt_2977, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_use_dense_2981, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _frontier_2916, finch_size(__frontier_2916_alt_2977, 0))
                        else
                            __frontier_2916_to_sparse_2990 = glam_release!(__frontier_2916_to_sparse_2990, glam_args)
                        end
                    else
                        _frontier_2916 = glam_release!(_frontier_2916, glam_args)
                        _frontier_2916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_2981, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_c94ef3e1925b44fda4d57489a03c63fd(_frontier_alt_2930, G, unvisited, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_2981, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _unvisited_alt_2941, _unvisited_in_dense_2943, frontier, level, level_idx, _frontier_2916, finch_size(_frontier_alt_2930, 0), finch_size(G, 1))
                    end
                    __frontier_2916_in_dense_2979 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_d9503a73551f4df1884246e3a024f464(__frontier_2916_use_dense_2981, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_in_dense_2979)
                    __frontier_2916_use_dense_2981 = glam_release!(__frontier_2916_use_dense_2981, glam_args)
                else
                    _push_pull_condition_2929 = glam_release!(_push_pull_condition_2929, glam_args)
                    ___frontier_2916_alt_2977_size_2992 = glam_size(__frontier_2916_alt_2977, 0)
                    __G_T_2919_size_2993 = glam_size(_G_T_2919, 0)
                    _unvisited_stored_2994 = glam_nnz(unvisited, _unvisited_nnz_count_2944, 0)
                    __frontier_alt_2930_size_2995 = glam_size(_frontier_alt_2930, 0)
                    __frontier_2916_est_2997 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2916_use_dense_2991 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_2991, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_919898c34e1143d3bcd7e241fb465a08(__G_T_2919_size_2993, _unvisited_stored_2994, __frontier_alt_2930_size_2995, __G_T_2919_stored_2996, ___frontier_2916_alt_2977_size_2992, __G_T_2919_stored_2925, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_est_2997, __frontier_2916_use_dense_2991)
                    ___frontier_2916_alt_2977_size_2992 = glam_release!(___frontier_2916_alt_2977_size_2992, glam_args)
                    __G_T_2919_size_2993 = glam_release!(__G_T_2919_size_2993, glam_args)
                    __frontier_2916_est_2997 = glam_release!(__frontier_2916_est_2997, glam_args)
                    __frontier_alt_2930_size_2995 = glam_release!(__frontier_alt_2930_size_2995, glam_args)
                    _unvisited_stored_2994 = glam_release!(_unvisited_stored_2994, glam_args)
                    if __frontier_2916_use_dense_2991[]
                        ___frontier_2916_alt_2977_nnz_count_2980 = glam_release!(___frontier_2916_alt_2977_nnz_count_2980, glam_args)
                        __frontier_2916_alt_2977 = glam_release!(__frontier_2916_alt_2977, glam_args)
                        __frontier_2916_alt_2977 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2919, 0), ))
                        ___frontier_2916_alt_2977_nnz_count_2980 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_4420 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ___frontier_2916_alt_2977_nnz_count_2980, ) = kernel_33d66efd2a294d3cb44baef1e96dc6d6(_frontier_alt_2930, _G_T_2919, unvisited, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, __frontier_2916_alt_2977, ___frontier_2916_alt_2977_nnz_count_2980, _short_circuit_4420, finch_size(_frontier_alt_2930, 0), finch_size(_G_T_2919, 0))
                        __frontier_2916_use_dense_2991 = glam_release!(__frontier_2916_use_dense_2991, glam_args)
                        _short_circuit_4420 = glam_release!(_short_circuit_4420, glam_args)
                        ___frontier_2916_alt_2977_stored_2998 = glam_nnz(__frontier_2916_alt_2977, ___frontier_2916_alt_2977_nnz_count_2980, 0)
                        ___frontier_2916_alt_2977_size_2999 = glam_size(__frontier_2916_alt_2977, 0)
                        __frontier_2916_use_dense_2991 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2916_to_sparse_3000 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_to_sparse_3000, __frontier_2916_use_dense_2991, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_1e563d43f35940aaa01f8289dd7b0e70(___frontier_2916_alt_2977_stored_2998, ___frontier_2916_alt_2977_size_2999, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_use_dense_2991, __frontier_2916_to_sparse_3000)
                        ___frontier_2916_alt_2977_size_2999 = glam_release!(___frontier_2916_alt_2977_size_2999, glam_args)
                        ___frontier_2916_alt_2977_stored_2998 = glam_release!(___frontier_2916_alt_2977_stored_2998, glam_args)
                        if __frontier_2916_to_sparse_3000[]
                            __frontier_2916_to_sparse_3000 = glam_release!(__frontier_2916_to_sparse_3000, glam_args)
                            _frontier_2916 = glam_release!(_frontier_2916, glam_args)
                            _frontier_2916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2916_alt_2977, 0), ))
                            (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_2991, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_641a2c76933c451d84b3f219e5fe1c8d(__frontier_2916_alt_2977, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_use_dense_2991, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _frontier_2916, finch_size(__frontier_2916_alt_2977, 0))
                        else
                            __frontier_2916_to_sparse_3000 = glam_release!(__frontier_2916_to_sparse_3000, glam_args)
                        end
                    else
                        _frontier_2916 = glam_release!(_frontier_2916, glam_args)
                        _frontier_2916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2919, 0), ))
                        _short_circuit_4480 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_2991, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_fc055e9c596f4dc19d9efff8e44177b3(_frontier_alt_2930, _G_T_2919, unvisited, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_2991, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, _frontier_2916, _short_circuit_4480, finch_size(_frontier_alt_2930, 0), finch_size(_G_T_2919, 0))
                        _short_circuit_4480 = glam_release!(_short_circuit_4480, glam_args)
                    end
                    __frontier_2916_in_dense_2979 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_d9503a73551f4df1884246e3a024f464(__frontier_2916_use_dense_2991, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_in_dense_2979)
                    __frontier_2916_use_dense_2991 = glam_release!(__frontier_2916_use_dense_2991, glam_args)
                end
            else
                _unvisited_use_dense_2945 = glam_release!(_unvisited_use_dense_2945, glam_args)
                _unvisited_stored_2923 = glam_dimension_size(_unvisited_alt_2941, 0)
                __G_T_2919_size_2924 = glam_size(_G_T_2919, 0)
                _frontier_size_2926 = glam_size(_frontier_alt_2930, 0)
                _push_pull_cost_2927 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2928 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2929 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _push_pull_condition_2929, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_972a1889caf840fa995fbe9adcb3b738(_frontier_stored_2920, _G_size_2921, _G_stored_2922, _unvisited_stored_2923, __G_T_2919_size_2924, __G_T_2919_stored_2925, _frontier_size_2926, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _push_pull_cost_2927, _push_pull_cost_2928, _push_pull_condition_2929)
                __G_T_2919_size_2924 = glam_release!(__G_T_2919_size_2924, glam_args)
                _G_size_2921 = glam_release!(_G_size_2921, glam_args)
                _frontier_size_2926 = glam_release!(_frontier_size_2926, glam_args)
                _frontier_stored_2920 = glam_release!(_frontier_stored_2920, glam_args)
                _push_pull_cost_2927 = glam_release!(_push_pull_cost_2927, glam_args)
                _push_pull_cost_2928 = glam_release!(_push_pull_cost_2928, glam_args)
                _unvisited_stored_2923 = glam_release!(_unvisited_stored_2923, glam_args)
                if _push_pull_condition_2929[]
                    _push_pull_condition_2929 = glam_release!(_push_pull_condition_2929, glam_args)
                    ___frontier_2916_alt_2977_size_3002 = glam_size(__frontier_2916_alt_2977, 0)
                    __frontier_alt_2930_size_3003 = glam_size(_frontier_alt_2930, 0)
                    _G_size_3004 = glam_size(G, 0)
                    __unvisited_alt_2941_stored_3006 = glam_dimension_size(_unvisited_alt_2941, 0)
                    __frontier_2916_est_3007 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2916_use_dense_3001 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3001, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_a3f43aa739dc4570a1035060dcb267aa(__frontier_alt_2930_size_3003, _G_size_3004, _G_stored_3005, __unvisited_alt_2941_stored_3006, ___frontier_2916_alt_2977_size_3002, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_est_3007, __frontier_2916_use_dense_3001)
                    ___frontier_2916_alt_2977_size_3002 = glam_release!(___frontier_2916_alt_2977_size_3002, glam_args)
                    __frontier_2916_est_3007 = glam_release!(__frontier_2916_est_3007, glam_args)
                    __frontier_alt_2930_size_3003 = glam_release!(__frontier_alt_2930_size_3003, glam_args)
                    __unvisited_alt_2941_stored_3006 = glam_release!(__unvisited_alt_2941_stored_3006, glam_args)
                    _G_size_3004 = glam_release!(_G_size_3004, glam_args)
                    if __frontier_2916_use_dense_3001[]
                        ___frontier_2916_alt_2977_nnz_count_2980 = glam_release!(___frontier_2916_alt_2977_nnz_count_2980, glam_args)
                        __frontier_2916_alt_2977 = glam_release!(__frontier_2916_alt_2977, glam_args)
                        __frontier_2916_alt_2977 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2916_alt_2977_nnz_count_2980 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ___frontier_2916_alt_2977_nnz_count_2980, ) = kernel_750379282a6d4deb82a1231a1d2995ce(_frontier_alt_2930, G, _unvisited_alt_2941, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _unvisited_in_dense_2943, frontier, level, level_idx, unvisited, __frontier_2916_alt_2977, ___frontier_2916_alt_2977_nnz_count_2980, finch_size(_frontier_alt_2930, 0), finch_size(G, 1))
                        __frontier_2916_use_dense_3001 = glam_release!(__frontier_2916_use_dense_3001, glam_args)
                        ___frontier_2916_alt_2977_stored_3008 = glam_nnz(__frontier_2916_alt_2977, ___frontier_2916_alt_2977_nnz_count_2980, 0)
                        ___frontier_2916_alt_2977_size_3009 = glam_size(__frontier_2916_alt_2977, 0)
                        __frontier_2916_use_dense_3001 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2916_to_sparse_3010 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_to_sparse_3010, __frontier_2916_use_dense_3001, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_1e563d43f35940aaa01f8289dd7b0e70(___frontier_2916_alt_2977_stored_3008, ___frontier_2916_alt_2977_size_3009, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_use_dense_3001, __frontier_2916_to_sparse_3010)
                        ___frontier_2916_alt_2977_size_3009 = glam_release!(___frontier_2916_alt_2977_size_3009, glam_args)
                        ___frontier_2916_alt_2977_stored_3008 = glam_release!(___frontier_2916_alt_2977_stored_3008, glam_args)
                        if __frontier_2916_to_sparse_3010[]
                            __frontier_2916_to_sparse_3010 = glam_release!(__frontier_2916_to_sparse_3010, glam_args)
                            _frontier_2916 = glam_release!(_frontier_2916, glam_args)
                            _frontier_2916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2916_alt_2977, 0), ))
                            (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3001, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_641a2c76933c451d84b3f219e5fe1c8d(__frontier_2916_alt_2977, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_use_dense_3001, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _frontier_2916, finch_size(__frontier_2916_alt_2977, 0))
                        else
                            __frontier_2916_to_sparse_3010 = glam_release!(__frontier_2916_to_sparse_3010, glam_args)
                        end
                    else
                        _frontier_2916 = glam_release!(_frontier_2916, glam_args)
                        _frontier_2916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3001, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_0799ebeb5db34e91bd3ee7dbc81a2be3(_frontier_alt_2930, G, _unvisited_alt_2941, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3001, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _unvisited_in_dense_2943, frontier, level, level_idx, unvisited, _frontier_2916, finch_size(_frontier_alt_2930, 0), finch_size(G, 1))
                    end
                    __frontier_2916_in_dense_2979 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_d9503a73551f4df1884246e3a024f464(__frontier_2916_use_dense_3001, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_in_dense_2979)
                    __frontier_2916_use_dense_3001 = glam_release!(__frontier_2916_use_dense_3001, glam_args)
                else
                    _push_pull_condition_2929 = glam_release!(_push_pull_condition_2929, glam_args)
                    ___frontier_2916_alt_2977_size_3012 = glam_size(__frontier_2916_alt_2977, 0)
                    __G_T_2919_size_3013 = glam_size(_G_T_2919, 0)
                    __unvisited_alt_2941_stored_3014 = glam_dimension_size(_unvisited_alt_2941, 0)
                    __frontier_alt_2930_size_3015 = glam_size(_frontier_alt_2930, 0)
                    __frontier_2916_est_3017 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2916_use_dense_3011 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3011, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_41b9c9fcc5c44d56a8fa63eedc40bc4b(__G_T_2919_size_3013, __unvisited_alt_2941_stored_3014, __frontier_alt_2930_size_3015, __G_T_2919_stored_3016, ___frontier_2916_alt_2977_size_3012, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_est_3017, __frontier_2916_use_dense_3011)
                    ___frontier_2916_alt_2977_size_3012 = glam_release!(___frontier_2916_alt_2977_size_3012, glam_args)
                    __G_T_2919_size_3013 = glam_release!(__G_T_2919_size_3013, glam_args)
                    __frontier_2916_est_3017 = glam_release!(__frontier_2916_est_3017, glam_args)
                    __frontier_alt_2930_size_3015 = glam_release!(__frontier_alt_2930_size_3015, glam_args)
                    __unvisited_alt_2941_stored_3014 = glam_release!(__unvisited_alt_2941_stored_3014, glam_args)
                    if __frontier_2916_use_dense_3011[]
                        ___frontier_2916_alt_2977_nnz_count_2980 = glam_release!(___frontier_2916_alt_2977_nnz_count_2980, glam_args)
                        __frontier_2916_alt_2977 = glam_release!(__frontier_2916_alt_2977, glam_args)
                        __frontier_2916_alt_2977 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2919, 0), ))
                        ___frontier_2916_alt_2977_nnz_count_2980 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_5202 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ___frontier_2916_alt_2977_nnz_count_2980, ) = kernel_c7fb10d3243645fd8fafc5a0b694b135(_frontier_alt_2930, _G_T_2919, _unvisited_alt_2941, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_alt_2977, ___frontier_2916_alt_2977_nnz_count_2980, _short_circuit_5202, finch_size(_frontier_alt_2930, 0), finch_size(_G_T_2919, 0))
                        __frontier_2916_use_dense_3011 = glam_release!(__frontier_2916_use_dense_3011, glam_args)
                        _short_circuit_5202 = glam_release!(_short_circuit_5202, glam_args)
                        ___frontier_2916_alt_2977_stored_3018 = glam_nnz(__frontier_2916_alt_2977, ___frontier_2916_alt_2977_nnz_count_2980, 0)
                        ___frontier_2916_alt_2977_size_3019 = glam_size(__frontier_2916_alt_2977, 0)
                        __frontier_2916_use_dense_3011 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2916_to_sparse_3020 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_to_sparse_3020, __frontier_2916_use_dense_3011, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_1e563d43f35940aaa01f8289dd7b0e70(___frontier_2916_alt_2977_stored_3018, ___frontier_2916_alt_2977_size_3019, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_use_dense_3011, __frontier_2916_to_sparse_3020)
                        ___frontier_2916_alt_2977_size_3019 = glam_release!(___frontier_2916_alt_2977_size_3019, glam_args)
                        ___frontier_2916_alt_2977_stored_3018 = glam_release!(___frontier_2916_alt_2977_stored_3018, glam_args)
                        if __frontier_2916_to_sparse_3020[]
                            __frontier_2916_to_sparse_3020 = glam_release!(__frontier_2916_to_sparse_3020, glam_args)
                            _frontier_2916 = glam_release!(_frontier_2916, glam_args)
                            _frontier_2916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2916_alt_2977, 0), ))
                            (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3011, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_641a2c76933c451d84b3f219e5fe1c8d(__frontier_2916_alt_2977, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_use_dense_3011, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _frontier_2916, finch_size(__frontier_2916_alt_2977, 0))
                        else
                            __frontier_2916_to_sparse_3020 = glam_release!(__frontier_2916_to_sparse_3020, glam_args)
                        end
                    else
                        _frontier_2916 = glam_release!(_frontier_2916, glam_args)
                        _frontier_2916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2919, 0), ))
                        _short_circuit_5262 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3011, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_78a62ad3fbe141efaba097f7fcb2ec07(_frontier_alt_2930, _G_T_2919, _unvisited_alt_2941, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3011, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _frontier_2916, _short_circuit_5262, finch_size(_frontier_alt_2930, 0), finch_size(_G_T_2919, 0))
                        _short_circuit_5262 = glam_release!(_short_circuit_5262, glam_args)
                    end
                    __frontier_2916_in_dense_2979 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_d9503a73551f4df1884246e3a024f464(__frontier_2916_use_dense_3011, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_in_dense_2979)
                    __frontier_2916_use_dense_3011 = glam_release!(__frontier_2916_use_dense_3011, glam_args)
                end
            end
        else
            _frontier_in_dense_2932 = glam_release!(_frontier_in_dense_2932, glam_args)
            (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_364f033966b1454eb49fab3c09ace861(level, frontier, level_idx, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, unvisited, finch_size(level, 0))
            _frontier_size_2961 = glam_size(frontier, 0)
            _frontier_stored_2962 = glam_dimension_size(frontier, 0)
            if _unvisited_in_dense_2943[]
                _unvisited_in_dense_2943 = glam_release!(_unvisited_in_dense_2943, glam_args)
                _unvisited_size_2960 = glam_size(unvisited, 0)
                _frontier_negated_2963 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _frontier_negated_2963, _unvisited_alt_2941, _unvisited_size_2960, G, frontier, level, level_idx, unvisited, ) = kernel_15dfed58fc5446e99da3c34100a84443(_frontier_size_2961, _frontier_stored_2962, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_size_2960, G, frontier, level, level_idx, unvisited, _frontier_negated_2963)
                _frontier_size_2961 = glam_release!(_frontier_size_2961, glam_args)
                _frontier_stored_2962 = glam_release!(_frontier_stored_2962, glam_args)
                _unvisited_stored_2964 = glam_nnz(unvisited, _unvisited_nnz_count_2944, 0)
                _unvisited_est_2965 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2959 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_use_dense_2959, G, frontier, level, level_idx, unvisited, ) = kernel_e7062a15cad041e69417b07894d508a3(_unvisited_stored_2964, _frontier_negated_2963, _unvisited_size_2960, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, G, frontier, level, level_idx, unvisited, _unvisited_est_2965, _unvisited_use_dense_2959)
                _frontier_negated_2963 = glam_release!(_frontier_negated_2963, glam_args)
                _unvisited_est_2965 = glam_release!(_unvisited_est_2965, glam_args)
                _unvisited_size_2960 = glam_release!(_unvisited_size_2960, glam_args)
                _unvisited_stored_2964 = glam_release!(_unvisited_stored_2964, glam_args)
                if _unvisited_use_dense_2959[]
                    _unvisited_nnz_delta_5671 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2944, ) = kernel_5704515139f344f7a16d0e72ee9f8b14(unvisited, frontier, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, G, level, level_idx, _unvisited_nnz_count_2944, _unvisited_nnz_delta_5671, finch_size(unvisited, 0))
                    _unvisited_nnz_delta_5671 = glam_release!(_unvisited_nnz_delta_5671, glam_args)
                    _unvisited_use_dense_2959 = glam_release!(_unvisited_use_dense_2959, glam_args)
                    _unvisited_stored_2966 = glam_nnz(unvisited, _unvisited_nnz_count_2944, 0)
                    _unvisited_size_2967 = glam_size(unvisited, 0)
                    _unvisited_use_dense_2959 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2968 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_to_sparse_2968, _unvisited_use_dense_2959, G, frontier, level, level_idx, unvisited, ) = kernel_20625991b96b479fac7ed1a196f6413b(_unvisited_stored_2966, _unvisited_size_2967, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_2959, _unvisited_to_sparse_2968)
                    _unvisited_size_2967 = glam_release!(_unvisited_size_2967, glam_args)
                    _unvisited_stored_2966 = glam_release!(_unvisited_stored_2966, glam_args)
                    if _unvisited_to_sparse_2968[]
                        _unvisited_to_sparse_2968 = glam_release!(_unvisited_to_sparse_2968, glam_args)
                        _unvisited_alt_2941 = glam_release!(_unvisited_alt_2941, glam_args)
                        _unvisited_alt_2941 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_use_dense_2959, G, frontier, level, level_idx, unvisited, ) = kernel_539e8bf814c5424a9634386d949d7406(unvisited, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_use_dense_2959, G, frontier, level, level_idx, _unvisited_alt_2941, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2968 = glam_release!(_unvisited_to_sparse_2968, glam_args)
                    end
                else
                    _unvisited_alt_2941 = glam_release!(_unvisited_alt_2941, glam_args)
                    _unvisited_alt_2941 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_use_dense_2959, G, frontier, level, level_idx, unvisited, ) = kernel_ff8c8a72a9e34aabaf425c7b98bf5e7f(unvisited, frontier, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_use_dense_2959, G, level, level_idx, _unvisited_alt_2941, finch_size(unvisited, 0))
                end
            else
                _unvisited_in_dense_2943 = glam_release!(_unvisited_in_dense_2943, glam_args)
                _unvisited_size_2969 = glam_size(unvisited, 0)
                _frontier_negated_2970 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _frontier_negated_2970, _unvisited_alt_2941, _unvisited_size_2969, G, frontier, level, level_idx, unvisited, ) = kernel_15dfed58fc5446e99da3c34100a84443(_frontier_size_2961, _frontier_stored_2962, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_size_2969, G, frontier, level, level_idx, unvisited, _frontier_negated_2970)
                _frontier_size_2961 = glam_release!(_frontier_size_2961, glam_args)
                _frontier_stored_2962 = glam_release!(_frontier_stored_2962, glam_args)
                __unvisited_alt_2941_stored_2971 = glam_dimension_size(_unvisited_alt_2941, 0)
                _unvisited_est_2972 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2959 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_use_dense_2959, G, frontier, level, level_idx, unvisited, ) = kernel_e7062a15cad041e69417b07894d508a3(__unvisited_alt_2941_stored_2971, _frontier_negated_2970, _unvisited_size_2969, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, G, frontier, level, level_idx, unvisited, _unvisited_est_2972, _unvisited_use_dense_2959)
                __unvisited_alt_2941_stored_2971 = glam_release!(__unvisited_alt_2941_stored_2971, glam_args)
                _frontier_negated_2970 = glam_release!(_frontier_negated_2970, glam_args)
                _unvisited_est_2972 = glam_release!(_unvisited_est_2972, glam_args)
                _unvisited_size_2969 = glam_release!(_unvisited_size_2969, glam_args)
                if _unvisited_use_dense_2959[]
                    _unvisited_nnz_count_2944 = glam_release!(_unvisited_nnz_count_2944, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_unvisited_alt_2941, 0), ))
                    _unvisited_nnz_count_2944 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2944, ) = kernel_5a5da4d4a7954a0e9b8a43b4ab2ec8ec(_unvisited_alt_2941, frontier, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, G, level, level_idx, unvisited, _unvisited_nnz_count_2944, finch_size(_unvisited_alt_2941, 0))
                    _unvisited_use_dense_2959 = glam_release!(_unvisited_use_dense_2959, glam_args)
                    _unvisited_stored_2973 = glam_nnz(unvisited, _unvisited_nnz_count_2944, 0)
                    _unvisited_size_2974 = glam_size(unvisited, 0)
                    _unvisited_use_dense_2959 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2975 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_to_sparse_2975, _unvisited_use_dense_2959, G, frontier, level, level_idx, unvisited, ) = kernel_20625991b96b479fac7ed1a196f6413b(_unvisited_stored_2973, _unvisited_size_2974, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_2959, _unvisited_to_sparse_2975)
                    _unvisited_size_2974 = glam_release!(_unvisited_size_2974, glam_args)
                    _unvisited_stored_2973 = glam_release!(_unvisited_stored_2973, glam_args)
                    if _unvisited_to_sparse_2975[]
                        _unvisited_to_sparse_2975 = glam_release!(_unvisited_to_sparse_2975, glam_args)
                        _unvisited_alt_2941 = glam_release!(_unvisited_alt_2941, glam_args)
                        _unvisited_alt_2941 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_use_dense_2959, G, frontier, level, level_idx, unvisited, ) = kernel_539e8bf814c5424a9634386d949d7406(unvisited, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_use_dense_2959, G, frontier, level, level_idx, _unvisited_alt_2941, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2975 = glam_release!(_unvisited_to_sparse_2975, glam_args)
                    end
                else
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_use_dense_2959, G, frontier, level, level_idx, unvisited, ) = kernel_f1142e9f6ac247388669f30286bf4f17(_unvisited_alt_2941, frontier, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_use_dense_2959, G, level, level_idx, unvisited, finch_size(_unvisited_alt_2941, 0))
                end
            end
            _unvisited_in_dense_2943 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, _unvisited_use_dense_2959, G, frontier, level, level_idx, unvisited, ) = kernel_dd55be3e1306463ebe60c900ca5ec357(_unvisited_use_dense_2959, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_2943)
            _frontier_stored_2920 = glam_dimension_size(frontier, 0)
            _G_size_2921 = glam_size(G, 0)
            if _unvisited_use_dense_2959[]
                _unvisited_use_dense_2959 = glam_release!(_unvisited_use_dense_2959, glam_args)
                _unvisited_stored_2923 = glam_nnz(unvisited, _unvisited_nnz_count_2944, 0)
                __G_T_2919_size_2924 = glam_size(_G_T_2919, 0)
                _frontier_size_2926 = glam_size(frontier, 0)
                _push_pull_cost_2927 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2928 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2929 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _push_pull_condition_2929, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_972a1889caf840fa995fbe9adcb3b738(_frontier_stored_2920, _G_size_2921, _G_stored_2922, _unvisited_stored_2923, __G_T_2919_size_2924, __G_T_2919_stored_2925, _frontier_size_2926, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _push_pull_cost_2927, _push_pull_cost_2928, _push_pull_condition_2929)
                __G_T_2919_size_2924 = glam_release!(__G_T_2919_size_2924, glam_args)
                _G_size_2921 = glam_release!(_G_size_2921, glam_args)
                _frontier_size_2926 = glam_release!(_frontier_size_2926, glam_args)
                _frontier_stored_2920 = glam_release!(_frontier_stored_2920, glam_args)
                _push_pull_cost_2927 = glam_release!(_push_pull_cost_2927, glam_args)
                _push_pull_cost_2928 = glam_release!(_push_pull_cost_2928, glam_args)
                _unvisited_stored_2923 = glam_release!(_unvisited_stored_2923, glam_args)
                if _push_pull_condition_2929[]
                    _push_pull_condition_2929 = glam_release!(_push_pull_condition_2929, glam_args)
                    ___frontier_2916_alt_2977_size_3022 = glam_size(__frontier_2916_alt_2977, 0)
                    _frontier_stored_3023 = glam_dimension_size(frontier, 0)
                    _G_size_3024 = glam_size(G, 0)
                    _unvisited_stored_3026 = glam_nnz(unvisited, _unvisited_nnz_count_2944, 0)
                    __frontier_2916_est_3027 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2916_use_dense_3021 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3021, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_92d8dacd9eb0429c8f3d9e12917c83d2(_frontier_stored_3023, _G_size_3024, _G_stored_3025, _unvisited_stored_3026, ___frontier_2916_alt_2977_size_3022, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_est_3027, __frontier_2916_use_dense_3021)
                    ___frontier_2916_alt_2977_size_3022 = glam_release!(___frontier_2916_alt_2977_size_3022, glam_args)
                    __frontier_2916_est_3027 = glam_release!(__frontier_2916_est_3027, glam_args)
                    _G_size_3024 = glam_release!(_G_size_3024, glam_args)
                    _frontier_stored_3023 = glam_release!(_frontier_stored_3023, glam_args)
                    _unvisited_stored_3026 = glam_release!(_unvisited_stored_3026, glam_args)
                    if __frontier_2916_use_dense_3021[]
                        ___frontier_2916_alt_2977_nnz_count_2980 = glam_release!(___frontier_2916_alt_2977_nnz_count_2980, glam_args)
                        __frontier_2916_alt_2977 = glam_release!(__frontier_2916_alt_2977, glam_args)
                        __frontier_2916_alt_2977 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2916_alt_2977_nnz_count_2980 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ___frontier_2916_alt_2977_nnz_count_2980, ) = kernel_adc201b874f14bb9ba7ef61cc43fcfbc(frontier, G, unvisited, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, level, level_idx, __frontier_2916_alt_2977, ___frontier_2916_alt_2977_nnz_count_2980, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_2916_use_dense_3021 = glam_release!(__frontier_2916_use_dense_3021, glam_args)
                        ___frontier_2916_alt_2977_stored_3028 = glam_nnz(__frontier_2916_alt_2977, ___frontier_2916_alt_2977_nnz_count_2980, 0)
                        ___frontier_2916_alt_2977_size_3029 = glam_size(__frontier_2916_alt_2977, 0)
                        __frontier_2916_use_dense_3021 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2916_to_sparse_3030 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_to_sparse_3030, __frontier_2916_use_dense_3021, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_1e563d43f35940aaa01f8289dd7b0e70(___frontier_2916_alt_2977_stored_3028, ___frontier_2916_alt_2977_size_3029, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_use_dense_3021, __frontier_2916_to_sparse_3030)
                        ___frontier_2916_alt_2977_size_3029 = glam_release!(___frontier_2916_alt_2977_size_3029, glam_args)
                        ___frontier_2916_alt_2977_stored_3028 = glam_release!(___frontier_2916_alt_2977_stored_3028, glam_args)
                        if __frontier_2916_to_sparse_3030[]
                            __frontier_2916_to_sparse_3030 = glam_release!(__frontier_2916_to_sparse_3030, glam_args)
                            _frontier_2916 = glam_release!(_frontier_2916, glam_args)
                            _frontier_2916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2916_alt_2977, 0), ))
                            (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3021, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_641a2c76933c451d84b3f219e5fe1c8d(__frontier_2916_alt_2977, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_use_dense_3021, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _frontier_2916, finch_size(__frontier_2916_alt_2977, 0))
                        else
                            __frontier_2916_to_sparse_3030 = glam_release!(__frontier_2916_to_sparse_3030, glam_args)
                        end
                    else
                        _frontier_2916 = glam_release!(_frontier_2916, glam_args)
                        _frontier_2916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3021, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_5dbb8e84ff4241e5be379c406339b7b5(frontier, G, unvisited, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3021, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, level, level_idx, _frontier_2916, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    __frontier_2916_in_dense_2979 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_d9503a73551f4df1884246e3a024f464(__frontier_2916_use_dense_3021, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_in_dense_2979)
                    __frontier_2916_use_dense_3021 = glam_release!(__frontier_2916_use_dense_3021, glam_args)
                else
                    _push_pull_condition_2929 = glam_release!(_push_pull_condition_2929, glam_args)
                    ___frontier_2916_alt_2977_size_3032 = glam_size(__frontier_2916_alt_2977, 0)
                    __G_T_2919_size_3033 = glam_size(_G_T_2919, 0)
                    _unvisited_stored_3034 = glam_nnz(unvisited, _unvisited_nnz_count_2944, 0)
                    _frontier_stored_3035 = glam_dimension_size(frontier, 0)
                    _frontier_size_3037 = glam_size(frontier, 0)
                    __frontier_2916_est_3038 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2916_use_dense_3031 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3031, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_e8546bc627ae4d749fe7f3c0a6639d10(__G_T_2919_size_3033, _unvisited_stored_3034, _frontier_stored_3035, __G_T_2919_stored_3036, _frontier_size_3037, ___frontier_2916_alt_2977_size_3032, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_est_3038, __frontier_2916_use_dense_3031)
                    ___frontier_2916_alt_2977_size_3032 = glam_release!(___frontier_2916_alt_2977_size_3032, glam_args)
                    __G_T_2919_size_3033 = glam_release!(__G_T_2919_size_3033, glam_args)
                    __frontier_2916_est_3038 = glam_release!(__frontier_2916_est_3038, glam_args)
                    _frontier_size_3037 = glam_release!(_frontier_size_3037, glam_args)
                    _frontier_stored_3035 = glam_release!(_frontier_stored_3035, glam_args)
                    _unvisited_stored_3034 = glam_release!(_unvisited_stored_3034, glam_args)
                    if __frontier_2916_use_dense_3031[]
                        ___frontier_2916_alt_2977_nnz_count_2980 = glam_release!(___frontier_2916_alt_2977_nnz_count_2980, glam_args)
                        __frontier_2916_alt_2977 = glam_release!(__frontier_2916_alt_2977, glam_args)
                        __frontier_2916_alt_2977 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2919, 0), ))
                        ___frontier_2916_alt_2977_nnz_count_2980 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_6727 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ___frontier_2916_alt_2977_nnz_count_2980, ) = kernel_bb4a6e69809d4df8b52d66fd1e8268a1(frontier, _G_T_2919, unvisited, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, level, level_idx, __frontier_2916_alt_2977, ___frontier_2916_alt_2977_nnz_count_2980, _short_circuit_6727, finch_size(frontier, 0), finch_size(_G_T_2919, 0))
                        __frontier_2916_use_dense_3031 = glam_release!(__frontier_2916_use_dense_3031, glam_args)
                        _short_circuit_6727 = glam_release!(_short_circuit_6727, glam_args)
                        ___frontier_2916_alt_2977_stored_3039 = glam_nnz(__frontier_2916_alt_2977, ___frontier_2916_alt_2977_nnz_count_2980, 0)
                        ___frontier_2916_alt_2977_size_3040 = glam_size(__frontier_2916_alt_2977, 0)
                        __frontier_2916_use_dense_3031 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2916_to_sparse_3041 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_to_sparse_3041, __frontier_2916_use_dense_3031, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_1e563d43f35940aaa01f8289dd7b0e70(___frontier_2916_alt_2977_stored_3039, ___frontier_2916_alt_2977_size_3040, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_use_dense_3031, __frontier_2916_to_sparse_3041)
                        ___frontier_2916_alt_2977_size_3040 = glam_release!(___frontier_2916_alt_2977_size_3040, glam_args)
                        ___frontier_2916_alt_2977_stored_3039 = glam_release!(___frontier_2916_alt_2977_stored_3039, glam_args)
                        if __frontier_2916_to_sparse_3041[]
                            __frontier_2916_to_sparse_3041 = glam_release!(__frontier_2916_to_sparse_3041, glam_args)
                            _frontier_2916 = glam_release!(_frontier_2916, glam_args)
                            _frontier_2916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2916_alt_2977, 0), ))
                            (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3031, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_641a2c76933c451d84b3f219e5fe1c8d(__frontier_2916_alt_2977, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_use_dense_3031, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _frontier_2916, finch_size(__frontier_2916_alt_2977, 0))
                        else
                            __frontier_2916_to_sparse_3041 = glam_release!(__frontier_2916_to_sparse_3041, glam_args)
                        end
                    else
                        _frontier_2916 = glam_release!(_frontier_2916, glam_args)
                        _frontier_2916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2919, 0), ))
                        _short_circuit_6787 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3031, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_08d1c3bdd12b4b57a52aa460c2de4604(frontier, _G_T_2919, unvisited, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3031, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, level, level_idx, _frontier_2916, _short_circuit_6787, finch_size(frontier, 0), finch_size(_G_T_2919, 0))
                        _short_circuit_6787 = glam_release!(_short_circuit_6787, glam_args)
                    end
                    __frontier_2916_in_dense_2979 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_d9503a73551f4df1884246e3a024f464(__frontier_2916_use_dense_3031, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_in_dense_2979)
                    __frontier_2916_use_dense_3031 = glam_release!(__frontier_2916_use_dense_3031, glam_args)
                end
            else
                _unvisited_use_dense_2959 = glam_release!(_unvisited_use_dense_2959, glam_args)
                _unvisited_stored_2923 = glam_dimension_size(_unvisited_alt_2941, 0)
                __G_T_2919_size_2924 = glam_size(_G_T_2919, 0)
                _frontier_size_2926 = glam_size(frontier, 0)
                _push_pull_cost_2927 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2928 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2929 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _push_pull_condition_2929, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_972a1889caf840fa995fbe9adcb3b738(_frontier_stored_2920, _G_size_2921, _G_stored_2922, _unvisited_stored_2923, __G_T_2919_size_2924, __G_T_2919_stored_2925, _frontier_size_2926, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _push_pull_cost_2927, _push_pull_cost_2928, _push_pull_condition_2929)
                __G_T_2919_size_2924 = glam_release!(__G_T_2919_size_2924, glam_args)
                _G_size_2921 = glam_release!(_G_size_2921, glam_args)
                _frontier_size_2926 = glam_release!(_frontier_size_2926, glam_args)
                _frontier_stored_2920 = glam_release!(_frontier_stored_2920, glam_args)
                _push_pull_cost_2927 = glam_release!(_push_pull_cost_2927, glam_args)
                _push_pull_cost_2928 = glam_release!(_push_pull_cost_2928, glam_args)
                _unvisited_stored_2923 = glam_release!(_unvisited_stored_2923, glam_args)
                if _push_pull_condition_2929[]
                    _push_pull_condition_2929 = glam_release!(_push_pull_condition_2929, glam_args)
                    ___frontier_2916_alt_2977_size_3043 = glam_size(__frontier_2916_alt_2977, 0)
                    _frontier_stored_3044 = glam_dimension_size(frontier, 0)
                    _G_size_3045 = glam_size(G, 0)
                    __unvisited_alt_2941_stored_3047 = glam_dimension_size(_unvisited_alt_2941, 0)
                    __frontier_2916_est_3048 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2916_use_dense_3042 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3042, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_e8b5d77e7b2e454a9f890514c60167ef(_frontier_stored_3044, _G_size_3045, _G_stored_3046, __unvisited_alt_2941_stored_3047, ___frontier_2916_alt_2977_size_3043, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_est_3048, __frontier_2916_use_dense_3042)
                    ___frontier_2916_alt_2977_size_3043 = glam_release!(___frontier_2916_alt_2977_size_3043, glam_args)
                    __frontier_2916_est_3048 = glam_release!(__frontier_2916_est_3048, glam_args)
                    __unvisited_alt_2941_stored_3047 = glam_release!(__unvisited_alt_2941_stored_3047, glam_args)
                    _G_size_3045 = glam_release!(_G_size_3045, glam_args)
                    _frontier_stored_3044 = glam_release!(_frontier_stored_3044, glam_args)
                    if __frontier_2916_use_dense_3042[]
                        ___frontier_2916_alt_2977_nnz_count_2980 = glam_release!(___frontier_2916_alt_2977_nnz_count_2980, glam_args)
                        __frontier_2916_alt_2977 = glam_release!(__frontier_2916_alt_2977, glam_args)
                        __frontier_2916_alt_2977 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2916_alt_2977_nnz_count_2980 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ___frontier_2916_alt_2977_nnz_count_2980, ) = kernel_47b5c6633731420a8865b990548e1bfc(frontier, G, _unvisited_alt_2941, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_in_dense_2943, level, level_idx, unvisited, __frontier_2916_alt_2977, ___frontier_2916_alt_2977_nnz_count_2980, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_2916_use_dense_3042 = glam_release!(__frontier_2916_use_dense_3042, glam_args)
                        ___frontier_2916_alt_2977_stored_3049 = glam_nnz(__frontier_2916_alt_2977, ___frontier_2916_alt_2977_nnz_count_2980, 0)
                        ___frontier_2916_alt_2977_size_3050 = glam_size(__frontier_2916_alt_2977, 0)
                        __frontier_2916_use_dense_3042 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2916_to_sparse_3051 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_to_sparse_3051, __frontier_2916_use_dense_3042, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_1e563d43f35940aaa01f8289dd7b0e70(___frontier_2916_alt_2977_stored_3049, ___frontier_2916_alt_2977_size_3050, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_use_dense_3042, __frontier_2916_to_sparse_3051)
                        ___frontier_2916_alt_2977_size_3050 = glam_release!(___frontier_2916_alt_2977_size_3050, glam_args)
                        ___frontier_2916_alt_2977_stored_3049 = glam_release!(___frontier_2916_alt_2977_stored_3049, glam_args)
                        if __frontier_2916_to_sparse_3051[]
                            __frontier_2916_to_sparse_3051 = glam_release!(__frontier_2916_to_sparse_3051, glam_args)
                            _frontier_2916 = glam_release!(_frontier_2916, glam_args)
                            _frontier_2916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2916_alt_2977, 0), ))
                            (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3042, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_641a2c76933c451d84b3f219e5fe1c8d(__frontier_2916_alt_2977, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_use_dense_3042, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _frontier_2916, finch_size(__frontier_2916_alt_2977, 0))
                        else
                            __frontier_2916_to_sparse_3051 = glam_release!(__frontier_2916_to_sparse_3051, glam_args)
                        end
                    else
                        _frontier_2916 = glam_release!(_frontier_2916, glam_args)
                        _frontier_2916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3042, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_a19c297e7bf84f988d6f7a9d0cad323d(frontier, G, _unvisited_alt_2941, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3042, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_alt_2930, _unvisited_in_dense_2943, level, level_idx, unvisited, _frontier_2916, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    __frontier_2916_in_dense_2979 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_d9503a73551f4df1884246e3a024f464(__frontier_2916_use_dense_3042, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_in_dense_2979)
                    __frontier_2916_use_dense_3042 = glam_release!(__frontier_2916_use_dense_3042, glam_args)
                else
                    _push_pull_condition_2929 = glam_release!(_push_pull_condition_2929, glam_args)
                    ___frontier_2916_alt_2977_size_3053 = glam_size(__frontier_2916_alt_2977, 0)
                    __G_T_2919_size_3054 = glam_size(_G_T_2919, 0)
                    __unvisited_alt_2941_stored_3055 = glam_dimension_size(_unvisited_alt_2941, 0)
                    _frontier_stored_3056 = glam_dimension_size(frontier, 0)
                    _frontier_size_3058 = glam_size(frontier, 0)
                    __frontier_2916_est_3059 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2916_use_dense_3052 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3052, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_31f5b493a05d4dfcb5d367f6b6ec9161(__G_T_2919_size_3054, __unvisited_alt_2941_stored_3055, _frontier_stored_3056, __G_T_2919_stored_3057, _frontier_size_3058, ___frontier_2916_alt_2977_size_3053, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_est_3059, __frontier_2916_use_dense_3052)
                    ___frontier_2916_alt_2977_size_3053 = glam_release!(___frontier_2916_alt_2977_size_3053, glam_args)
                    __G_T_2919_size_3054 = glam_release!(__G_T_2919_size_3054, glam_args)
                    __frontier_2916_est_3059 = glam_release!(__frontier_2916_est_3059, glam_args)
                    __unvisited_alt_2941_stored_3055 = glam_release!(__unvisited_alt_2941_stored_3055, glam_args)
                    _frontier_size_3058 = glam_release!(_frontier_size_3058, glam_args)
                    _frontier_stored_3056 = glam_release!(_frontier_stored_3056, glam_args)
                    if __frontier_2916_use_dense_3052[]
                        ___frontier_2916_alt_2977_nnz_count_2980 = glam_release!(___frontier_2916_alt_2977_nnz_count_2980, glam_args)
                        __frontier_2916_alt_2977 = glam_release!(__frontier_2916_alt_2977, glam_args)
                        __frontier_2916_alt_2977 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2919, 0), ))
                        ___frontier_2916_alt_2977_nnz_count_2980 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_7511 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ___frontier_2916_alt_2977_nnz_count_2980, ) = kernel_d4d7d767631b45bbb65d75b789ab71c5(frontier, _G_T_2919, _unvisited_alt_2941, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_in_dense_2943, G, level, level_idx, unvisited, __frontier_2916_alt_2977, ___frontier_2916_alt_2977_nnz_count_2980, _short_circuit_7511, finch_size(frontier, 0), finch_size(_G_T_2919, 0))
                        __frontier_2916_use_dense_3052 = glam_release!(__frontier_2916_use_dense_3052, glam_args)
                        _short_circuit_7511 = glam_release!(_short_circuit_7511, glam_args)
                        ___frontier_2916_alt_2977_stored_3060 = glam_nnz(__frontier_2916_alt_2977, ___frontier_2916_alt_2977_nnz_count_2980, 0)
                        ___frontier_2916_alt_2977_size_3061 = glam_size(__frontier_2916_alt_2977, 0)
                        __frontier_2916_use_dense_3052 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2916_to_sparse_3062 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_to_sparse_3062, __frontier_2916_use_dense_3052, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_1e563d43f35940aaa01f8289dd7b0e70(___frontier_2916_alt_2977_stored_3060, ___frontier_2916_alt_2977_size_3061, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_use_dense_3052, __frontier_2916_to_sparse_3062)
                        ___frontier_2916_alt_2977_size_3061 = glam_release!(___frontier_2916_alt_2977_size_3061, glam_args)
                        ___frontier_2916_alt_2977_stored_3060 = glam_release!(___frontier_2916_alt_2977_stored_3060, glam_args)
                        if __frontier_2916_to_sparse_3062[]
                            __frontier_2916_to_sparse_3062 = glam_release!(__frontier_2916_to_sparse_3062, glam_args)
                            _frontier_2916 = glam_release!(_frontier_2916, glam_args)
                            _frontier_2916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2916_alt_2977, 0), ))
                            (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3052, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_641a2c76933c451d84b3f219e5fe1c8d(__frontier_2916_alt_2977, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_use_dense_3052, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _frontier_2916, finch_size(__frontier_2916_alt_2977, 0))
                        else
                            __frontier_2916_to_sparse_3062 = glam_release!(__frontier_2916_to_sparse_3062, glam_args)
                        end
                    else
                        _frontier_2916 = glam_release!(_frontier_2916, glam_args)
                        _frontier_2916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2919, 0), ))
                        _short_circuit_7571 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3052, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_9e3876daa38747578bc6ac6bf21d440e(frontier, _G_T_2919, _unvisited_alt_2941, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_use_dense_3052, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_alt_2930, _unvisited_in_dense_2943, G, level, level_idx, unvisited, _frontier_2916, _short_circuit_7571, finch_size(frontier, 0), finch_size(_G_T_2919, 0))
                        _short_circuit_7571 = glam_release!(_short_circuit_7571, glam_args)
                    end
                    __frontier_2916_in_dense_2979 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_d9503a73551f4df1884246e3a024f464(__frontier_2916_use_dense_3052, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_2916_in_dense_2979)
                    __frontier_2916_use_dense_3052 = glam_release!(__frontier_2916_use_dense_3052, glam_args)
                end
            end
        end
        __frontier_alt_2930_size_2935 = glam_size(_frontier_alt_2930, 0)
        if __frontier_2916_in_dense_2979[]
            __frontier_2916_stored_2936 = glam_nnz(__frontier_2916_alt_2977, ___frontier_2916_alt_2977_nnz_count_2980, 0)
            _frontier_est_2937 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_2934 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _frontier_use_dense_2934, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_c03480e61923456387f8d4e0dd2484d3(__frontier_2916_stored_2936, __frontier_alt_2930_size_2935, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _frontier_est_2937, _frontier_use_dense_2934)
            __frontier_2916_stored_2936 = glam_release!(__frontier_2916_stored_2936, glam_args)
            __frontier_alt_2930_size_2935 = glam_release!(__frontier_alt_2930_size_2935, glam_args)
            _frontier_est_2937 = glam_release!(_frontier_est_2937, glam_args)
            if _frontier_use_dense_2934[]
                __frontier_alt_2930_nnz_count_2933 = glam_release!(__frontier_alt_2930_nnz_count_2933, glam_args)
                _frontier_alt_2930 = glam_release!(_frontier_alt_2930, glam_args)
                _frontier_alt_2930 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_2916_alt_2977, 0), ))
                __frontier_alt_2930_nnz_count_2933 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_alt_2930_nnz_count_2933, ) = kernel_f65cc91fe9d04494b37c8570177820dc(__frontier_2916_alt_2977, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _frontier_alt_2930, __frontier_alt_2930_nnz_count_2933, finch_size(__frontier_2916_alt_2977, 0))
                _frontier_use_dense_2934 = glam_release!(_frontier_use_dense_2934, glam_args)
                __frontier_alt_2930_stored_2938 = glam_nnz(_frontier_alt_2930, __frontier_alt_2930_nnz_count_2933, 0)
                __frontier_alt_2930_size_2939 = glam_size(_frontier_alt_2930, 0)
                _frontier_use_dense_2934 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_2940 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _frontier_to_sparse_2940, _frontier_use_dense_2934, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_c3eb96674c9d4778a0300891ca15bdd1(__frontier_alt_2930_stored_2938, __frontier_alt_2930_size_2939, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _frontier_use_dense_2934, _frontier_to_sparse_2940)
                __frontier_alt_2930_size_2939 = glam_release!(__frontier_alt_2930_size_2939, glam_args)
                __frontier_alt_2930_stored_2938 = glam_release!(__frontier_alt_2930_stored_2938, glam_args)
                if _frontier_to_sparse_2940[]
                    _frontier_to_sparse_2940 = glam_release!(_frontier_to_sparse_2940, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2916_alt_2977, 0), ))
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _frontier_use_dense_2934, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_b5a16423a87e4538a94d304960365d60(__frontier_2916_alt_2977, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _frontier_use_dense_2934, _unvisited_alt_2941, _unvisited_in_dense_2943, G, level, level_idx, unvisited, frontier, finch_size(__frontier_2916_alt_2977, 0))
                else
                    _frontier_to_sparse_2940 = glam_release!(_frontier_to_sparse_2940, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2916_alt_2977, 0), ))
                (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _frontier_use_dense_2934, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_b5a16423a87e4538a94d304960365d60(__frontier_2916_alt_2977, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _frontier_use_dense_2934, _unvisited_alt_2941, _unvisited_in_dense_2943, G, level, level_idx, unvisited, frontier, finch_size(__frontier_2916_alt_2977, 0))
            end
        else
            __frontier_2916_stored_2936 = glam_dimension_size(_frontier_2916, 0)
            _frontier_est_2937 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_2934 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _frontier_use_dense_2934, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_c03480e61923456387f8d4e0dd2484d3(__frontier_2916_stored_2936, __frontier_alt_2930_size_2935, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _frontier_est_2937, _frontier_use_dense_2934)
            __frontier_2916_stored_2936 = glam_release!(__frontier_2916_stored_2936, glam_args)
            __frontier_alt_2930_size_2935 = glam_release!(__frontier_alt_2930_size_2935, glam_args)
            _frontier_est_2937 = glam_release!(_frontier_est_2937, glam_args)
            if _frontier_use_dense_2934[]
                __frontier_alt_2930_nnz_count_2933 = glam_release!(__frontier_alt_2930_nnz_count_2933, glam_args)
                _frontier_alt_2930 = glam_release!(_frontier_alt_2930, glam_args)
                _frontier_alt_2930 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_2916, 0), ))
                __frontier_alt_2930_nnz_count_2933 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, __frontier_alt_2930_nnz_count_2933, ) = kernel_828a4f4c5c5947bf9f6b7e990373e67a(_frontier_2916, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _frontier_alt_2930, __frontier_alt_2930_nnz_count_2933, finch_size(_frontier_2916, 0))
                _frontier_use_dense_2934 = glam_release!(_frontier_use_dense_2934, glam_args)
                __frontier_alt_2930_stored_2938 = glam_nnz(_frontier_alt_2930, __frontier_alt_2930_nnz_count_2933, 0)
                __frontier_alt_2930_size_2939 = glam_size(_frontier_alt_2930, 0)
                _frontier_use_dense_2934 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_2940 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _frontier_to_sparse_2940, _frontier_use_dense_2934, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_c3eb96674c9d4778a0300891ca15bdd1(__frontier_alt_2930_stored_2938, __frontier_alt_2930_size_2939, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, _frontier_use_dense_2934, _frontier_to_sparse_2940)
                __frontier_alt_2930_size_2939 = glam_release!(__frontier_alt_2930_size_2939, glam_args)
                __frontier_alt_2930_stored_2938 = glam_release!(__frontier_alt_2930_stored_2938, glam_args)
                if _frontier_to_sparse_2940[]
                    _frontier_to_sparse_2940 = glam_release!(_frontier_to_sparse_2940, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_2930, 0), ))
                    (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _frontier_use_dense_2934, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_9ae91958429c4f0f9a87bec278e79cd2(_frontier_alt_2930, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_use_dense_2934, _unvisited_alt_2941, _unvisited_in_dense_2943, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_2930, 0))
                else
                    _frontier_to_sparse_2940 = glam_release!(_frontier_to_sparse_2940, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_2916, 0), ))
                (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _frontier_use_dense_2934, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_d762dca420664dfa91d5c0f713ee8528(_frontier_2916, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_alt_2930, _frontier_use_dense_2934, _unvisited_alt_2941, _unvisited_in_dense_2943, G, level, level_idx, unvisited, frontier, finch_size(_frontier_2916, 0))
            end
        end
        _frontier_in_dense_2932 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _frontier_in_dense_2932, _frontier_use_dense_2934, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, ) = kernel_a62d21c11cec49cab2eeba31bf142122(_frontier_use_dense_2934, level_idx, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, unvisited, _frontier_in_dense_2932)
        if _frontier_use_dense_2934[]
            _frontier_use_dense_2934 = glam_release!(_frontier_use_dense_2934, glam_args)
            __frontier_alt_2930_stored_3063 = glam_nnz(_frontier_alt_2930, __frontier_alt_2930_nnz_count_2933, 0)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _frontier_in_dense_2932, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_2448b9afa3ea418c8399cc818b022ae6(__frontier_alt_2930_stored_3063, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _frontier_in_dense_2932, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, nonempty)
            __frontier_alt_2930_stored_3063 = glam_release!(__frontier_alt_2930_stored_3063, glam_args)
        else
            _frontier_use_dense_2934 = glam_release!(_frontier_use_dense_2934, glam_args)
            _frontier_stored_3064 = glam_dimension_size(frontier, 0)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _frontier_in_dense_2932, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_2448b9afa3ea418c8399cc818b022ae6(_frontier_stored_3064, __G_T_2919_stored_2925, __G_T_2919_stored_2996, __G_T_2919_stored_3016, __G_T_2919_stored_3036, __G_T_2919_stored_3057, __frontier_2916_alt_2977, __frontier_2916_in_dense_2979, _G_T_2919, _G_stored_2922, _G_stored_2985, _G_stored_3005, _G_stored_3025, _G_stored_3046, _frontier_2916, _frontier_alt_2930, _frontier_in_dense_2932, _unvisited_alt_2941, _unvisited_in_dense_2943, G, frontier, level, level_idx, unvisited, nonempty)
            _frontier_stored_3064 = glam_release!(_frontier_stored_3064, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_2916_alt_2977_nnz_count_2980 = glam_release!(___frontier_2916_alt_2977_nnz_count_2980, glam_args)
    __G_T_2919_stored_2925 = glam_release!(__G_T_2919_stored_2925, glam_args)
    __G_T_2919_stored_2996 = glam_release!(__G_T_2919_stored_2996, glam_args)
    __G_T_2919_stored_3016 = glam_release!(__G_T_2919_stored_3016, glam_args)
    __G_T_2919_stored_3036 = glam_release!(__G_T_2919_stored_3036, glam_args)
    __G_T_2919_stored_3057 = glam_release!(__G_T_2919_stored_3057, glam_args)
    __frontier_2916_alt_2977 = glam_release!(__frontier_2916_alt_2977, glam_args)
    __frontier_alt_2930_nnz_count_2933 = glam_release!(__frontier_alt_2930_nnz_count_2933, glam_args)
    _G_T_2919 = glam_release!(_G_T_2919, glam_args)
    _G_stored_2922 = glam_release!(_G_stored_2922, glam_args)
    _G_stored_2985 = glam_release!(_G_stored_2985, glam_args)
    _G_stored_3005 = glam_release!(_G_stored_3005, glam_args)
    _G_stored_3025 = glam_release!(_G_stored_3025, glam_args)
    _G_stored_3046 = glam_release!(_G_stored_3046, glam_args)
    _frontier_2916 = glam_release!(_frontier_2916, glam_args)
    _frontier_alt_2930 = glam_release!(_frontier_alt_2930, glam_args)
    _unvisited_alt_2941 = glam_release!(_unvisited_alt_2941, glam_args)
    _unvisited_nnz_count_2944 = glam_release!(_unvisited_nnz_count_2944, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_2932[]
        _frontier_in_dense_2932 = glam_release!(_frontier_in_dense_2932, glam_args)
    else
        _frontier_in_dense_2932 = glam_release!(_frontier_in_dense_2932, glam_args)
    end
    _unvisited_in_alt_2976 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_2916_in_dense_2979, _unvisited_in_alt_2976, level, ) = kernel_a5c12d29e2e946a39e2771328306dfda(_unvisited_in_dense_2943, __frontier_2916_in_dense_2979, level, _unvisited_in_alt_2976)
    _unvisited_in_dense_2943 = glam_release!(_unvisited_in_dense_2943, glam_args)
    if _unvisited_in_alt_2976[]
        _unvisited_in_alt_2976 = glam_release!(_unvisited_in_alt_2976, glam_args)
    else
        _unvisited_in_alt_2976 = glam_release!(_unvisited_in_alt_2976, glam_args)
    end
    if __frontier_2916_in_dense_2979[]
        __frontier_2916_in_dense_2979 = glam_release!(__frontier_2916_in_dense_2979, glam_args)
    else
        __frontier_2916_in_dense_2979 = glam_release!(__frontier_2916_in_dense_2979, glam_args)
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
