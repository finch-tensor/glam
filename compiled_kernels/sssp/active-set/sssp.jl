module Glam_sssp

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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12340_nnz_count#12349 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#12339, #active#12340, D, D_new, G, ##active#12340_nnz_count#12349
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = 1
    Finch.@finch_kernel function kernel_52f8eaaeb96b49bba269c9d26bafaf0e_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v0 .= Inf
        v0[identity(v1[] + 1)] <<Finch.initwrite(Inf)>>= 0.0
        v4 .= Inf
        v6 .= 0
        v5 .= Inf
        for v13 = 1:v7
            let v14 = v0[v13]
                v4[v13] <<Finch.initwrite(Inf)>>= v14
                v6[] += !isequal(v14,Inf)
                v5[v13] <<Finch.initwrite(Inf)>>= v14
            end
        end
        return v5,v4,v0,v2,v3,v6
    end
end)

function kernel_52f8eaaeb96b49bba269c9d26bafaf0e(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_results = kernel_52f8eaaeb96b49bba269c9d26bafaf0e_scalars(v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, v7)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#12342 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_new#12341, #D_prev#12339, #active#12340, #changed#12342, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c6286580ac9f40818d951fa8e130f082_scalars(v0,v1,v2,v3,v4,v5)
        v5[] := true
        return v0,v1,v2,v5,v3,v4
    end
end)

function kernel_c6286580ac9f40818d951fa8e130f082(v0, v1, v2, v3, v4, v5)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_c6286580ac9f40818d951fa8e130f082_scalars(v0, v1, v2, v3, v4, glam_s_v5)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 2
# arguments: ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#12342 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12340_in_dense#12348 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12340_alt#12346, ##active#12340_in_dense#12348, #D_new_new#12341, #D_prev#12339, #active#12340, #changed#12342, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_28c200e0fc4e4b5f883139b26c149702_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

function kernel_28c200e0fc4e4b5f883139b26c149702(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_results = kernel_28c200e0fc4e4b5f883139b26c149702_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 3
# arguments: ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12340_in_dense#12348 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#12342 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_in_dense#12361, ##active#12340_alt#12346, ##active#12340_in_dense#12348, #D_new_new#12341, #D_prev#12339, #active#12340, #changed#12342, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_7e04adf162874a95be2741bd78dbb423_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_7e04adf162874a95be2741bd78dbb423(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_7e04adf162874a95be2741bd78dbb423_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 4
# arguments: ##active#12340_stored#12365 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#12366 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12341_size#12364 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12341_est#12368 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12341_use_dense#12363 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_use_dense#12363, ##active#12340_alt#12346, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4a35be3797604c78b55a22816ecbf469_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v13[] := (v12[] > (0.04 * v3[]))
        return v4,v13,v5,v6,v7,v2,v8,v9,v10,v11
    end
end)

function kernel_4a35be3797604c78b55a22816ecbf469(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_4a35be3797604c78b55a22816ecbf469_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 5
# arguments: #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_nnz_count#12362 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#12341_alt#12359, ##active#12340_alt#12346, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G, ##D_new_new#12341_nnz_count#12362
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_58f3eb928b244f1f87b324e9f9ba2397_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v8 .= Inf
        for v18 = 1:v10
            let v19 = v0[v18]
                if !isequal(v19,Inf)
                    for v20 = 1:v12
                        v8[v20] <<min>>= (v19 + v1[v20,v18])
                    end
                end
            end
        end
        v9 .= 0
        for v21 = 1:v12
            v9[] += !isequal(v8[v21],Inf)
        end
        return v2,v3,v8,v4,v5,v6,v0,v7,v1,v9
    end
end)

function kernel_58f3eb928b244f1f87b324e9f9ba2397(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_58f3eb928b244f1f87b324e9f9ba2397_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v12)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 6
# arguments: ##D_new_new#12341_stored#12369 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12341_size#12370 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12341_use_dense#12363 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12341_to_sparse#12371 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_to_sparse#12371, ##D_new_new#12341_use_dense#12363, ##active#12340_alt#12346, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3fde7381318d48168c9afb85199afc17_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := (v0[] > (0.04 * v1[]))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v12,v11,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_3fde7381318d48168c9afb85199afc17(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_3fde7381318d48168c9afb85199afc17_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 7
# arguments: #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_use_dense#12363 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_use_dense#12363, ##active#12340_alt#12346, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
    Finch.@finch_kernel function kernel_1eeb7363e6c247c0984cd2db60baf4a3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= Inf
        for v18 = 1:v10
            let v19 = v0[v18]
                if !isequal(v19,Inf)
                    v9[v18] <<Finch.initwrite(Inf)>>= v19
                end
            end
        end
        return v9,v1,v2,v0,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_1eeb7363e6c247c0984cd2db60baf4a3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_1eeb7363e6c247c0984cd2db60baf4a3_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 8
# arguments: #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12341_use_dense#12363 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_use_dense#12363, ##active#12340_alt#12346, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_592fcb1eeee54f50a587f3944509ae1b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v9 .= Inf
        for v18 = 1:v10
            let v19 = v0[v18]
                if !isequal(v19,Inf)
                    for v20 = 1:v12
                        let v21 = v1[v20,v18]
                            if !isequal((v19 + v21),Inf)
                                v9[v20] <<min>>= (v19 + v21)
                            end
                        end
                    end
                end
            end
        end
        return v9,v2,v3,v4,v5,v6,v7,v0,v8,v1
    end
end)

function kernel_592fcb1eeee54f50a587f3944509ae1b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_592fcb1eeee54f50a587f3944509ae1b_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 9
# arguments: ##D_new_new#12341_use_dense#12363 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_in_dense#12361, ##active#12340_alt#12346, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a47f654f2b304d30bcfbbd5adef9e511_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_a47f654f2b304d30bcfbbd5adef9e511(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_a47f654f2b304d30bcfbbd5adef9e511_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 10
# arguments: ###active#12340_alt#12346_stored#12374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#12375 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12341_size#12373 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12341_est#12377 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12341_use_dense#12372 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_use_dense#12372, ##active#12340_alt#12346, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b71cde482a6d479fa52cd0772e578562_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v13[] := (v12[] > (0.04 * v3[]))
        return v4,v13,v5,v6,v7,v8,v2,v9,v10,v11
    end
end)

function kernel_b71cde482a6d479fa52cd0772e578562(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_b71cde482a6d479fa52cd0772e578562_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 11
# arguments: ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_nnz_count#12362 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#12341_alt#12359, ##active#12340_alt#12346, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G, ##D_new_new#12341_nnz_count#12362
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_60231e5a6ec04998b67a01251f993e84_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v8 .= Inf
        for v18 = 1:v10
            let v19 = v0[v18]
                if !isequal(v19,Inf)
                    for v20 = 1:v12
                        v8[v20] <<min>>= (v19 + v1[v20,v18])
                    end
                end
            end
        end
        v9 .= 0
        for v21 = 1:v12
            v9[] += !isequal(v8[v21],Inf)
        end
        return v2,v0,v8,v3,v4,v5,v6,v7,v1,v9
    end
end)

function kernel_60231e5a6ec04998b67a01251f993e84(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_60231e5a6ec04998b67a01251f993e84_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 12
# arguments: ##D_new_new#12341_stored#12378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12341_size#12379 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12341_use_dense#12372 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12341_to_sparse#12380 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_to_sparse#12380, ##D_new_new#12341_use_dense#12372, ##active#12340_alt#12346, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
# reuses kernel_3fde7381318d48168c9afb85199afc17

# block kernel 13
# arguments: #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_use_dense#12372 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_use_dense#12372, ##active#12340_alt#12346, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
# reuses kernel_1eeb7363e6c247c0984cd2db60baf4a3

# block kernel 14
# arguments: ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12341_use_dense#12372 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_use_dense#12372, ##active#12340_alt#12346, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_d8572711e3294d2c8997faa586486dc6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v9 .= Inf
        for v18 = 1:v10
            let v19 = v0[v18]
                if !isequal(v19,Inf)
                    for v20 = 1:v12
                        let v21 = v1[v20,v18]
                            if !isequal((v19 + v21),Inf)
                                v9[v20] <<min>>= (v19 + v21)
                            end
                        end
                    end
                end
            end
        end
        return v9,v2,v0,v3,v4,v5,v6,v7,v8,v1
    end
end)

function kernel_d8572711e3294d2c8997faa586486dc6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_d8572711e3294d2c8997faa586486dc6_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 15
# arguments: ##D_new_new#12341_use_dense#12372 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_in_dense#12361, ##active#12340_alt#12346, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
# reuses kernel_a47f654f2b304d30bcfbbd5adef9e511

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_in_dense#12361, ##active#12340_alt#12346, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
    Finch.@finch_kernel function kernel_fcb361f612244924a14f8787aa64be4e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_fcb361f612244924a14f8787aa64be4e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_fcb361f612244924a14f8787aa64be4e_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 17
# arguments: #D_stored#12352 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12341_stored#12353 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12340_size#12351 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12340_est#12354 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12340_use_dense#12350 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_in_dense#12361, ##active#12340_alt#12346, ##active#12340_use_dense#12350, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_255a3699240f41ab83e9d2c1727bbd71_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min(min(v0[],v1[]),v2[])
        v14[] := (v13[] > (0.04 * v2[]))
        return v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_255a3699240f41ab83e9d2c1727bbd71(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_255a3699240f41ab83e9d2c1727bbd71_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 18
# arguments: #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12340_nnz_count#12349 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_in_dense#12361, ##active#12340_alt#12346, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G, ##active#12340_nnz_count#12349
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
    Finch.@finch_kernel function kernel_76a2b5dbd3b94b2aaaac73eb59a860c6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        v10 .= 0
        for v19 = 1:v11
            let v20 = v2[v19]
                let v21 = v1[v19]
                    let v22 = v0[v19]
                        v9[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf)
                        v10[] += !isequal(ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf),Inf)
                    end
                end
            end
        end
        return v3,v4,v5,v0,v1,v6,v7,v9,v2,v8,v10
    end
end)

function kernel_76a2b5dbd3b94b2aaaac73eb59a860c6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_76a2b5dbd3b94b2aaaac73eb59a860c6_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 19
# arguments: ##active#12340_stored#12355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12340_size#12356 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12340_use_dense#12350 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_to_sparse#12357 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_in_dense#12361, ##active#12340_alt#12346, ##active#12340_to_sparse#12357, ##active#12340_use_dense#12350, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_94d7c4c3d9e14334aaf49e7f79825152_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] > (0.04 * v1[]))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v3,v4,v13,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_94d7c4c3d9e14334aaf49e7f79825152(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_94d7c4c3d9e14334aaf49e7f79825152_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 20
# arguments: #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_use_dense#12350 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_in_dense#12361, ##active#12340_alt#12346, ##active#12340_use_dense#12350, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_9f6f3a8188184322a8217289c44970c0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v19 = 1:v11
            let v20 = v0[v19]
                if !isequal(v20,Inf)
                    v10[v19] <<Finch.initwrite(Inf)>>= v20
                end
            end
        end
        return v1,v2,v10,v3,v4,v5,v6,v7,v0,v8,v9
    end
end)

function kernel_9f6f3a8188184322a8217289c44970c0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_9f6f3a8188184322a8217289c44970c0_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 21
# arguments: #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_use_dense#12350 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_in_dense#12361, ##active#12340_alt#12346, ##active#12340_use_dense#12350, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_bd2cf9b7b4be405994d90aadeb0825e0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v19 = 1:v11
            let v20 = v2[v19]
                let v21 = v1[v19]
                    let v22 = v0[v19]
                        if !isequal(ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf),Inf)
                            v10[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf)
                        end
                    end
                end
            end
        end
        return v3,v4,v10,v5,v0,v1,v6,v7,v8,v2,v9
    end
end)

function kernel_bd2cf9b7b4be405994d90aadeb0825e0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_bd2cf9b7b4be405994d90aadeb0825e0_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 22
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_in_dense#12361, ##active#12340_alt#12346, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
    Finch.@finch_kernel function kernel_7e01d4761de04f0b87ddc231e7f69c54_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_7e01d4761de04f0b87ddc231e7f69c54(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_7e01d4761de04f0b87ddc231e7f69c54_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 23
# arguments: #D_stored#12352 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12341_stored#12353 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12340_size#12351 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12340_est#12354 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12340_use_dense#12350 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_in_dense#12361, ##active#12340_alt#12346, ##active#12340_use_dense#12350, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
# reuses kernel_255a3699240f41ab83e9d2c1727bbd71

# block kernel 24
# arguments: ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12340_nnz_count#12349 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_in_dense#12361, ##active#12340_alt#12346, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G, ##active#12340_nnz_count#12349
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
    Finch.@finch_kernel function kernel_c6e2274fcac24f03b4065ec0efc10197_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        v10 .= 0
        for v19 = 1:v11
            let v20 = v2[v19]
                let v21 = v1[v19]
                    let v22 = v0[v19]
                        v9[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf)
                        v10[] += !isequal(ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf),Inf)
                    end
                end
            end
        end
        return v0,v3,v4,v5,v1,v6,v7,v9,v2,v8,v10
    end
end)

function kernel_c6e2274fcac24f03b4065ec0efc10197(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_c6e2274fcac24f03b4065ec0efc10197_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 25
# arguments: ##active#12340_stored#12355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12340_size#12356 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12340_use_dense#12350 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_to_sparse#12357 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_in_dense#12361, ##active#12340_alt#12346, ##active#12340_to_sparse#12357, ##active#12340_use_dense#12350, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
# reuses kernel_94d7c4c3d9e14334aaf49e7f79825152

# block kernel 26
# arguments: #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_use_dense#12350 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_in_dense#12361, ##active#12340_alt#12346, ##active#12340_use_dense#12350, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
# reuses kernel_9f6f3a8188184322a8217289c44970c0

# block kernel 27
# arguments: ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_use_dense#12350 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_in_dense#12361, ##active#12340_alt#12346, ##active#12340_use_dense#12350, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_8d083d8e35444e488122da6a34d8bb2c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v19 = 1:v11
            let v20 = v2[v19]
                let v21 = v1[v19]
                    let v22 = v0[v19]
                        if !isequal(ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf),Inf)
                            v10[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf)
                        end
                    end
                end
            end
        end
        return v0,v3,v10,v4,v5,v1,v6,v7,v8,v2,v9
    end
end)

function kernel_8d083d8e35444e488122da6a34d8bb2c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_8d083d8e35444e488122da6a34d8bb2c_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 28
# arguments: ##active#12340_use_dense#12350 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12340_in_dense#12348 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_in_dense#12361, ##active#12340_alt#12346, ##active#12340_in_dense#12348, ##active#12340_use_dense#12350, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_179a1e9c62da46f791e701cdf88cc820_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_179a1e9c62da46f791e701cdf88cc820(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_179a1e9c62da46f791e701cdf88cc820_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 29
# arguments: #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12340_in_dense#12348 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#12342 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_in_dense#12361, ##active#12340_alt#12346, ##active#12340_in_dense#12348, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, #changed#12342, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
    Finch.@finch_kernel function kernel_525c50c3665b498c889414c0405b4086_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v20 = 1:v12
            let v21 = v0[v20]
                if !isequal(v21,Inf)
                    v2[v20] := v1[v20]
                end
                v11[] |= !isequal(v21,Inf)
            end
        end
        return v3,v4,v5,v6,v7,v2,v8,v9,v0,v11,v1,v10
    end
end)

function kernel_525c50c3665b498c889414c0405b4086(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_525c50c3665b498c889414c0405b4086_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 30
# arguments: ##active#12340_alt#12346 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12339 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_alt#12359 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12340_in_dense#12348 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12340 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#12342 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12341_alt#12359, ##D_new_new#12341_in_dense#12361, ##active#12340_alt#12346, ##active#12340_in_dense#12348, #D_new_new#12341, #D_prev#12339, #G_stored#12367, #G_stored#12376, #active#12340, #changed#12342, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
    Finch.@finch_kernel function kernel_b9981199b15349f488147d2fcbec3814_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v20 = 1:v12
            let v21 = v0[v20]
                if !isequal(v21,Inf)
                    v2[v20] := v1[v20]
                end
                v11[] |= !isequal(v21,Inf)
            end
        end
        return v3,v4,v0,v5,v6,v2,v7,v8,v9,v11,v1,v10
    end
end)

function kernel_b9981199b15349f488147d2fcbec3814(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_b9981199b15349f488147d2fcbec3814_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 31
# arguments: ##active#12340_in_dense#12348 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12340_in_alt#12358 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12341_in_dense#12361, ##active#12340_in_alt#12358, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b1a4f02982d94f6b9440d510cbede3ec_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_b1a4f02982d94f6b9440d510cbede3ec(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_b1a4f02982d94f6b9440d510cbede3ec_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 32
# arguments: ##D_new_new#12341_in_dense#12361 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12341_in_alt#12381 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12341_in_alt#12381, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_e6c6baadc7304a80a4fdaa0598a3d097_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_e6c6baadc7304a80a4fdaa0598a3d097(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_e6c6baadc7304a80a4fdaa0598a3d097_scalars(glam_s_v0, v1, glam_s_v2)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

glam_alloc_1(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))

function sssp(G, source)
    local nG0, D, D_new, _active_12340, _D_prev_12339, __active_12340_nnz_count_12349, _init_arg_12345, _D_new_new_12341, __D_new_new_12341_nnz_count_12362, _changed_12342, _init_arg_12347, __active_12340_alt_12346, __active_12340_in_dense_12348, _init_arg_12360, __D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, _G_stored_12367, _G_stored_12376, __D_new_new_12341_size_12364, __active_12340_stored_12365, _G_size_12366, __D_new_new_12341_est_12368, __D_new_new_12341_use_dense_12363, __D_new_new_12341_stored_12369, __D_new_new_12341_size_12370, __D_new_new_12341_to_sparse_12371, __D_new_new_12341_size_12373, ___active_12340_alt_12346_stored_12374, _G_size_12375, __D_new_new_12341_est_12377, __D_new_new_12341_use_dense_12372, __D_new_new_12341_stored_12378, __D_new_new_12341_size_12379, __D_new_new_12341_to_sparse_12380, __active_12340_size_12351, _D_stored_12352, __D_new_new_12341_stored_12353, __active_12340_est_12354, __active_12340_use_dense_12350, __active_12340_stored_12355, __active_12340_size_12356, __active_12340_to_sparse_12357, __active_12340_in_alt_12358, __D_new_new_12341_in_alt_12381
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _active_12340 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), ))
    _D_prev_12339 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), ))
    __active_12340_nnz_count_12349 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_D_prev_12339, _active_12340, D, D_new, G, __active_12340_nnz_count_12349, ) = kernel_52f8eaaeb96b49bba269c9d26bafaf0e(D, source, D_new, G, _active_12340, _D_prev_12339, __active_12340_nnz_count_12349, finch_size(D, 0))
    _init_arg_12345 = glam_size(D_new, 0)
    D_new = glam_release!(D_new, glam_args)
    _D_new_new_12341 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12345[]))), Int(_init_arg_12345[])))
    _init_arg_12345 = glam_release!(_init_arg_12345, glam_args)
    __D_new_new_12341_nnz_count_12362 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _changed_12342 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_D_new_new_12341, _D_prev_12339, _active_12340, _changed_12342, D, G, ) = kernel_c6286580ac9f40818d951fa8e130f082(_D_new_new_12341, _D_prev_12339, _active_12340, D, G, _changed_12342)
    _init_arg_12347 = glam_size(_active_12340, 0)
    __active_12340_alt_12346 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12347[]))), Int(_init_arg_12347[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_12347[])), Finch.PlusOneVector(Int64[])))
    _init_arg_12347 = glam_release!(_init_arg_12347, glam_args)
    __active_12340_in_dense_12348 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__active_12340_alt_12346, __active_12340_in_dense_12348, _D_new_new_12341, _D_prev_12339, _active_12340, _changed_12342, D, G, ) = kernel_28c200e0fc4e4b5f883139b26c149702(__active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _active_12340, _changed_12342, D, G, __active_12340_in_dense_12348)
    _init_arg_12360 = glam_size(_D_new_new_12341, 0)
    __D_new_new_12341_alt_12359 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12360[]))), Int(_init_arg_12360[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_12360[])), Finch.PlusOneVector(Int64[])))
    _init_arg_12360 = glam_release!(_init_arg_12360, glam_args)
    __D_new_new_12341_in_dense_12361 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, __active_12340_in_dense_12348, _D_new_new_12341, _D_prev_12339, _active_12340, _changed_12342, D, G, ) = kernel_7e04adf162874a95be2741bd78dbb423(__D_new_new_12341_alt_12359, __active_12340_alt_12346, __active_12340_in_dense_12348, _D_new_new_12341, _D_prev_12339, _active_12340, _changed_12342, D, G, __D_new_new_12341_in_dense_12361)
    _G_stored_12367 = glam_dimension_size(G, 1)
    _G_stored_12376 = glam_dimension_size(G, 1)
    while _changed_12342[]
        _changed_12342 = glam_release!(_changed_12342, glam_args)
        __D_new_new_12341_in_dense_12361 = glam_release!(__D_new_new_12341_in_dense_12361, glam_args)
        if __active_12340_in_dense_12348[]
            __active_12340_in_dense_12348 = glam_release!(__active_12340_in_dense_12348, glam_args)
            __D_new_new_12341_size_12364 = glam_size(_D_new_new_12341, 0)
            __active_12340_stored_12365 = glam_nnz(_active_12340, __active_12340_nnz_count_12349, 0)
            _G_size_12366 = glam_size(G, 0)
            __D_new_new_12341_est_12368 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_12341_use_dense_12363 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12341_alt_12359, __D_new_new_12341_use_dense_12363, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_4a35be3797604c78b55a22816ecbf469(__active_12340_stored_12365, _G_size_12366, _G_stored_12367, __D_new_new_12341_size_12364, __D_new_new_12341_alt_12359, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12376, _active_12340, D, G, __D_new_new_12341_est_12368, __D_new_new_12341_use_dense_12363)
            __D_new_new_12341_est_12368 = glam_release!(__D_new_new_12341_est_12368, glam_args)
            __D_new_new_12341_size_12364 = glam_release!(__D_new_new_12341_size_12364, glam_args)
            __active_12340_stored_12365 = glam_release!(__active_12340_stored_12365, glam_args)
            _G_size_12366 = glam_release!(_G_size_12366, glam_args)
            if __D_new_new_12341_use_dense_12363[]
                __D_new_new_12341_nnz_count_12362 = glam_release!(__D_new_new_12341_nnz_count_12362, glam_args)
                _D_new_new_12341 = glam_release!(_D_new_new_12341, glam_args)
                _D_new_new_12341 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(G, 1), ))
                __D_new_new_12341_nnz_count_12362 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_12341_alt_12359, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, __D_new_new_12341_nnz_count_12362, ) = kernel_58f3eb928b244f1f87b324e9f9ba2397(_active_12340, G, __D_new_new_12341_alt_12359, __active_12340_alt_12346, _D_prev_12339, _G_stored_12367, _G_stored_12376, D, _D_new_new_12341, __D_new_new_12341_nnz_count_12362, finch_size(_active_12340, 0), finch_size(G, 1))
                __D_new_new_12341_use_dense_12363 = glam_release!(__D_new_new_12341_use_dense_12363, glam_args)
                __D_new_new_12341_stored_12369 = glam_nnz(_D_new_new_12341, __D_new_new_12341_nnz_count_12362, 0)
                __D_new_new_12341_size_12370 = glam_size(_D_new_new_12341, 0)
                __D_new_new_12341_use_dense_12363 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_12341_to_sparse_12371 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_12341_alt_12359, __D_new_new_12341_to_sparse_12371, __D_new_new_12341_use_dense_12363, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_3fde7381318d48168c9afb85199afc17(__D_new_new_12341_stored_12369, __D_new_new_12341_size_12370, __D_new_new_12341_alt_12359, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, __D_new_new_12341_use_dense_12363, __D_new_new_12341_to_sparse_12371)
                __D_new_new_12341_size_12370 = glam_release!(__D_new_new_12341_size_12370, glam_args)
                __D_new_new_12341_stored_12369 = glam_release!(__D_new_new_12341_stored_12369, glam_args)
                if __D_new_new_12341_to_sparse_12371[]
                    __D_new_new_12341_to_sparse_12371 = glam_release!(__D_new_new_12341_to_sparse_12371, glam_args)
                    __D_new_new_12341_alt_12359 = glam_release!(__D_new_new_12341_alt_12359, glam_args)
                    __D_new_new_12341_alt_12359 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_12341, 0), ))
                    (__D_new_new_12341_alt_12359, __D_new_new_12341_use_dense_12363, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_1eeb7363e6c247c0984cd2db60baf4a3(_D_new_new_12341, __D_new_new_12341_use_dense_12363, __active_12340_alt_12346, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, __D_new_new_12341_alt_12359, finch_size(_D_new_new_12341, 0))
                else
                    __D_new_new_12341_to_sparse_12371 = glam_release!(__D_new_new_12341_to_sparse_12371, glam_args)
                end
            else
                __D_new_new_12341_alt_12359 = glam_release!(__D_new_new_12341_alt_12359, glam_args)
                __D_new_new_12341_alt_12359 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                (__D_new_new_12341_alt_12359, __D_new_new_12341_use_dense_12363, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_592fcb1eeee54f50a587f3944509ae1b(_active_12340, G, __D_new_new_12341_use_dense_12363, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, D, __D_new_new_12341_alt_12359, finch_size(_active_12340, 0), finch_size(G, 1))
            end
            __D_new_new_12341_in_dense_12361 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_a47f654f2b304d30bcfbbd5adef9e511(__D_new_new_12341_use_dense_12363, __D_new_new_12341_alt_12359, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, __D_new_new_12341_in_dense_12361)
            __D_new_new_12341_use_dense_12363 = glam_release!(__D_new_new_12341_use_dense_12363, glam_args)
        else
            __active_12340_in_dense_12348 = glam_release!(__active_12340_in_dense_12348, glam_args)
            __D_new_new_12341_size_12373 = glam_size(_D_new_new_12341, 0)
            ___active_12340_alt_12346_stored_12374 = glam_dimension_size(__active_12340_alt_12346, 0)
            _G_size_12375 = glam_size(G, 0)
            __D_new_new_12341_est_12377 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_12341_use_dense_12372 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12341_alt_12359, __D_new_new_12341_use_dense_12372, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_b71cde482a6d479fa52cd0772e578562(___active_12340_alt_12346_stored_12374, _G_size_12375, _G_stored_12376, __D_new_new_12341_size_12373, __D_new_new_12341_alt_12359, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _active_12340, D, G, __D_new_new_12341_est_12377, __D_new_new_12341_use_dense_12372)
            ___active_12340_alt_12346_stored_12374 = glam_release!(___active_12340_alt_12346_stored_12374, glam_args)
            __D_new_new_12341_est_12377 = glam_release!(__D_new_new_12341_est_12377, glam_args)
            __D_new_new_12341_size_12373 = glam_release!(__D_new_new_12341_size_12373, glam_args)
            _G_size_12375 = glam_release!(_G_size_12375, glam_args)
            if __D_new_new_12341_use_dense_12372[]
                __D_new_new_12341_nnz_count_12362 = glam_release!(__D_new_new_12341_nnz_count_12362, glam_args)
                _D_new_new_12341 = glam_release!(_D_new_new_12341, glam_args)
                _D_new_new_12341 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(G, 1), ))
                __D_new_new_12341_nnz_count_12362 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_12341_alt_12359, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, __D_new_new_12341_nnz_count_12362, ) = kernel_60231e5a6ec04998b67a01251f993e84(__active_12340_alt_12346, G, __D_new_new_12341_alt_12359, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, _D_new_new_12341, __D_new_new_12341_nnz_count_12362, finch_size(__active_12340_alt_12346, 0), finch_size(G, 1))
                __D_new_new_12341_use_dense_12372 = glam_release!(__D_new_new_12341_use_dense_12372, glam_args)
                __D_new_new_12341_stored_12378 = glam_nnz(_D_new_new_12341, __D_new_new_12341_nnz_count_12362, 0)
                __D_new_new_12341_size_12379 = glam_size(_D_new_new_12341, 0)
                __D_new_new_12341_use_dense_12372 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_12341_to_sparse_12380 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_12341_alt_12359, __D_new_new_12341_to_sparse_12380, __D_new_new_12341_use_dense_12372, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_3fde7381318d48168c9afb85199afc17(__D_new_new_12341_stored_12378, __D_new_new_12341_size_12379, __D_new_new_12341_alt_12359, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, __D_new_new_12341_use_dense_12372, __D_new_new_12341_to_sparse_12380)
                __D_new_new_12341_size_12379 = glam_release!(__D_new_new_12341_size_12379, glam_args)
                __D_new_new_12341_stored_12378 = glam_release!(__D_new_new_12341_stored_12378, glam_args)
                if __D_new_new_12341_to_sparse_12380[]
                    __D_new_new_12341_to_sparse_12380 = glam_release!(__D_new_new_12341_to_sparse_12380, glam_args)
                    __D_new_new_12341_alt_12359 = glam_release!(__D_new_new_12341_alt_12359, glam_args)
                    __D_new_new_12341_alt_12359 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_12341, 0), ))
                    (__D_new_new_12341_alt_12359, __D_new_new_12341_use_dense_12372, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_1eeb7363e6c247c0984cd2db60baf4a3(_D_new_new_12341, __D_new_new_12341_use_dense_12372, __active_12340_alt_12346, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, __D_new_new_12341_alt_12359, finch_size(_D_new_new_12341, 0))
                else
                    __D_new_new_12341_to_sparse_12380 = glam_release!(__D_new_new_12341_to_sparse_12380, glam_args)
                end
            else
                __D_new_new_12341_alt_12359 = glam_release!(__D_new_new_12341_alt_12359, glam_args)
                __D_new_new_12341_alt_12359 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                (__D_new_new_12341_alt_12359, __D_new_new_12341_use_dense_12372, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_d8572711e3294d2c8997faa586486dc6(__active_12340_alt_12346, G, __D_new_new_12341_use_dense_12372, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, __D_new_new_12341_alt_12359, finch_size(__active_12340_alt_12346, 0), finch_size(G, 1))
            end
            __D_new_new_12341_in_dense_12361 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_a47f654f2b304d30bcfbbd5adef9e511(__D_new_new_12341_use_dense_12372, __D_new_new_12341_alt_12359, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, __D_new_new_12341_in_dense_12361)
            __D_new_new_12341_use_dense_12372 = glam_release!(__D_new_new_12341_use_dense_12372, glam_args)
        end
        if __D_new_new_12341_in_dense_12361[]
            (__D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_fcb361f612244924a14f8787aa64be4e(D, _D_new_new_12341, __D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, G, finch_size(D, 0))
            __active_12340_size_12351 = glam_size(_active_12340, 0)
            _D_stored_12352 = glam_dimension_size(D, 0)
            __D_new_new_12341_stored_12353 = glam_nnz(_D_new_new_12341, __D_new_new_12341_nnz_count_12362, 0)
            __active_12340_est_12354 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_12340_use_dense_12350 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, __active_12340_use_dense_12350, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_255a3699240f41ab83e9d2c1727bbd71(_D_stored_12352, __D_new_new_12341_stored_12353, __active_12340_size_12351, __D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, __active_12340_est_12354, __active_12340_use_dense_12350)
            __D_new_new_12341_stored_12353 = glam_release!(__D_new_new_12341_stored_12353, glam_args)
            __active_12340_est_12354 = glam_release!(__active_12340_est_12354, glam_args)
            __active_12340_size_12351 = glam_release!(__active_12340_size_12351, glam_args)
            _D_stored_12352 = glam_release!(_D_stored_12352, glam_args)
            if __active_12340_use_dense_12350[]
                __active_12340_nnz_count_12349 = glam_release!(__active_12340_nnz_count_12349, glam_args)
                _active_12340 = glam_release!(_active_12340, glam_args)
                _active_12340 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_new_new_12341, 0), ))
                __active_12340_nnz_count_12349 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, __active_12340_nnz_count_12349, ) = kernel_76a2b5dbd3b94b2aaaac73eb59a860c6(_D_new_new_12341, _D_prev_12339, D, __D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, _G_stored_12367, _G_stored_12376, G, _active_12340, __active_12340_nnz_count_12349, finch_size(_D_new_new_12341, 0))
                __active_12340_use_dense_12350 = glam_release!(__active_12340_use_dense_12350, glam_args)
                __active_12340_stored_12355 = glam_nnz(_active_12340, __active_12340_nnz_count_12349, 0)
                __active_12340_size_12356 = glam_size(_active_12340, 0)
                __active_12340_use_dense_12350 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_12340_to_sparse_12357 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, __active_12340_to_sparse_12357, __active_12340_use_dense_12350, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_94d7c4c3d9e14334aaf49e7f79825152(__active_12340_stored_12355, __active_12340_size_12356, __D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, __active_12340_use_dense_12350, __active_12340_to_sparse_12357)
                __active_12340_size_12356 = glam_release!(__active_12340_size_12356, glam_args)
                __active_12340_stored_12355 = glam_release!(__active_12340_stored_12355, glam_args)
                if __active_12340_to_sparse_12357[]
                    __active_12340_to_sparse_12357 = glam_release!(__active_12340_to_sparse_12357, glam_args)
                    __active_12340_alt_12346 = glam_release!(__active_12340_alt_12346, glam_args)
                    __active_12340_alt_12346 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_12340, 0), ))
                    (__D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, __active_12340_use_dense_12350, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_9f6f3a8188184322a8217289c44970c0(_active_12340, __D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_use_dense_12350, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, D, G, __active_12340_alt_12346, finch_size(_active_12340, 0))
                else
                    __active_12340_to_sparse_12357 = glam_release!(__active_12340_to_sparse_12357, glam_args)
                end
            else
                __active_12340_alt_12346 = glam_release!(__active_12340_alt_12346, glam_args)
                __active_12340_alt_12346 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_12341, 0), ))
                (__D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, __active_12340_use_dense_12350, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_bd2cf9b7b4be405994d90aadeb0825e0(_D_new_new_12341, _D_prev_12339, D, __D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_use_dense_12350, _G_stored_12367, _G_stored_12376, _active_12340, G, __active_12340_alt_12346, finch_size(_D_new_new_12341, 0))
            end
        else
            (__D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_7e01d4761de04f0b87ddc231e7f69c54(D, __D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, G, finch_size(D, 0))
            __active_12340_size_12351 = glam_size(_active_12340, 0)
            _D_stored_12352 = glam_dimension_size(D, 0)
            __D_new_new_12341_stored_12353 = glam_dimension_size(__D_new_new_12341_alt_12359, 0)
            __active_12340_est_12354 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_12340_use_dense_12350 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, __active_12340_use_dense_12350, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_255a3699240f41ab83e9d2c1727bbd71(_D_stored_12352, __D_new_new_12341_stored_12353, __active_12340_size_12351, __D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, __active_12340_est_12354, __active_12340_use_dense_12350)
            __D_new_new_12341_stored_12353 = glam_release!(__D_new_new_12341_stored_12353, glam_args)
            __active_12340_est_12354 = glam_release!(__active_12340_est_12354, glam_args)
            __active_12340_size_12351 = glam_release!(__active_12340_size_12351, glam_args)
            _D_stored_12352 = glam_release!(_D_stored_12352, glam_args)
            if __active_12340_use_dense_12350[]
                __active_12340_nnz_count_12349 = glam_release!(__active_12340_nnz_count_12349, glam_args)
                _active_12340 = glam_release!(_active_12340, glam_args)
                _active_12340 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_new_new_12341_alt_12359, 0), ))
                __active_12340_nnz_count_12349 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, __active_12340_nnz_count_12349, ) = kernel_c6e2274fcac24f03b4065ec0efc10197(__D_new_new_12341_alt_12359, _D_prev_12339, D, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, _D_new_new_12341, _G_stored_12367, _G_stored_12376, G, _active_12340, __active_12340_nnz_count_12349, finch_size(__D_new_new_12341_alt_12359, 0))
                __active_12340_use_dense_12350 = glam_release!(__active_12340_use_dense_12350, glam_args)
                __active_12340_stored_12355 = glam_nnz(_active_12340, __active_12340_nnz_count_12349, 0)
                __active_12340_size_12356 = glam_size(_active_12340, 0)
                __active_12340_use_dense_12350 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_12340_to_sparse_12357 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, __active_12340_to_sparse_12357, __active_12340_use_dense_12350, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_94d7c4c3d9e14334aaf49e7f79825152(__active_12340_stored_12355, __active_12340_size_12356, __D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, __active_12340_use_dense_12350, __active_12340_to_sparse_12357)
                __active_12340_size_12356 = glam_release!(__active_12340_size_12356, glam_args)
                __active_12340_stored_12355 = glam_release!(__active_12340_stored_12355, glam_args)
                if __active_12340_to_sparse_12357[]
                    __active_12340_to_sparse_12357 = glam_release!(__active_12340_to_sparse_12357, glam_args)
                    __active_12340_alt_12346 = glam_release!(__active_12340_alt_12346, glam_args)
                    __active_12340_alt_12346 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_12340, 0), ))
                    (__D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, __active_12340_use_dense_12350, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_9f6f3a8188184322a8217289c44970c0(_active_12340, __D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_use_dense_12350, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, D, G, __active_12340_alt_12346, finch_size(_active_12340, 0))
                else
                    __active_12340_to_sparse_12357 = glam_release!(__active_12340_to_sparse_12357, glam_args)
                end
            else
                __active_12340_alt_12346 = glam_release!(__active_12340_alt_12346, glam_args)
                __active_12340_alt_12346 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__D_new_new_12341_alt_12359, 0), ))
                (__D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, __active_12340_use_dense_12350, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_8d083d8e35444e488122da6a34d8bb2c(__D_new_new_12341_alt_12359, _D_prev_12339, D, __D_new_new_12341_in_dense_12361, __active_12340_use_dense_12350, _D_new_new_12341, _G_stored_12367, _G_stored_12376, _active_12340, G, __active_12340_alt_12346, finch_size(__D_new_new_12341_alt_12359, 0))
            end
        end
        __active_12340_in_dense_12348 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, __active_12340_in_dense_12348, __active_12340_use_dense_12350, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, ) = kernel_179a1e9c62da46f791e701cdf88cc820(__active_12340_use_dense_12350, __D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, D, G, __active_12340_in_dense_12348)
        if __active_12340_use_dense_12350[]
            __active_12340_use_dense_12350 = glam_release!(__active_12340_use_dense_12350, glam_args)
            _changed_12342 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, __active_12340_in_dense_12348, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, _changed_12342, D, G, ) = kernel_525c50c3665b498c889414c0405b4086(_active_12340, D, _D_prev_12339, __D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, __active_12340_in_dense_12348, _D_new_new_12341, _G_stored_12367, _G_stored_12376, G, _changed_12342, finch_size(_active_12340, 0))
        else
            __active_12340_use_dense_12350 = glam_release!(__active_12340_use_dense_12350, glam_args)
            _changed_12342 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_alt_12346, __active_12340_in_dense_12348, _D_new_new_12341, _D_prev_12339, _G_stored_12367, _G_stored_12376, _active_12340, _changed_12342, D, G, ) = kernel_b9981199b15349f488147d2fcbec3814(__active_12340_alt_12346, D, _D_prev_12339, __D_new_new_12341_alt_12359, __D_new_new_12341_in_dense_12361, __active_12340_in_dense_12348, _D_new_new_12341, _G_stored_12367, _G_stored_12376, _active_12340, G, _changed_12342, finch_size(__active_12340_alt_12346, 0))
        end
    end
    _changed_12342 = glam_release!(_changed_12342, glam_args)
    __active_12340_in_alt_12358 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_12341_in_dense_12361, __active_12340_in_alt_12358, D, ) = kernel_b1a4f02982d94f6b9440d510cbede3ec(__active_12340_in_dense_12348, __D_new_new_12341_in_dense_12361, D, __active_12340_in_alt_12358)
    __D_new_new_12341_alt_12359 = glam_release!(__D_new_new_12341_alt_12359, glam_args)
    __D_new_new_12341_nnz_count_12362 = glam_release!(__D_new_new_12341_nnz_count_12362, glam_args)
    __active_12340_alt_12346 = glam_release!(__active_12340_alt_12346, glam_args)
    __active_12340_in_dense_12348 = glam_release!(__active_12340_in_dense_12348, glam_args)
    __active_12340_nnz_count_12349 = glam_release!(__active_12340_nnz_count_12349, glam_args)
    _D_new_new_12341 = glam_release!(_D_new_new_12341, glam_args)
    _D_prev_12339 = glam_release!(_D_prev_12339, glam_args)
    _G_stored_12367 = glam_release!(_G_stored_12367, glam_args)
    _G_stored_12376 = glam_release!(_G_stored_12376, glam_args)
    _active_12340 = glam_release!(_active_12340, glam_args)
    if __active_12340_in_alt_12358[]
        __active_12340_in_alt_12358 = glam_release!(__active_12340_in_alt_12358, glam_args)
    else
        __active_12340_in_alt_12358 = glam_release!(__active_12340_in_alt_12358, glam_args)
    end
    __D_new_new_12341_in_alt_12381 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_12341_in_alt_12381, D, ) = kernel_e6c6baadc7304a80a4fdaa0598a3d097(__D_new_new_12341_in_dense_12361, D, __D_new_new_12341_in_alt_12381)
    __D_new_new_12341_in_dense_12361 = glam_release!(__D_new_new_12341_in_dense_12361, glam_args)
    if __D_new_new_12341_in_alt_12381[]
        __D_new_new_12341_in_alt_12381 = glam_release!(__D_new_new_12341_in_alt_12381, glam_args)
    else
        __D_new_new_12341_in_alt_12381 = glam_release!(__D_new_new_12341_in_alt_12381, glam_args)
    end
    return (D, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = sssp(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
